# ── Shared per-modality MLP encoder ───────────────────────────────────────
# Three models sharing identical per-modality MLP encoders, differing only in the fusion mechanism.

class ModalityEncoder(nn.Module):
    """
    Three-layer MLP encoder: d_in → 512 → 256 → 128.

    Architecture:
        Linear(d_in, 512) → BatchNorm → ReLU
        Linear(512, 256)  → BatchNorm → ReLU → Dropout(0.3)
        Linear(256, 128)  → LayerNorm

    The LayerNorm at the output ensures all modality embeddings
    are on the same scale before fusion — important for attention.
    """
    def __init__(self, d_in=2000, d_out=128, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 512), nn.BatchNorm1d(512), nn.ReLU(),
            nn.Linear(512, 256),  nn.BatchNorm1d(256), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, d_out),
        )
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x):
        return self.norm(self.net(x))


# ── Cox head ──────────────────────────────────────────────────────────────
class CoxHead(nn.Module):
    """Linear layer mapping fused embedding → scalar log-risk score."""
    def __init__(self, d_in=128, n_cohorts=5):
        super().__init__()
        # Cohort embedding adds cancer-type-specific baseline hazard
        self.cohort_emb = nn.Embedding(n_cohorts, 16)
        self.fc = nn.Linear(d_in + 16, 1)

    def forward(self, z, cohort):
        c_emb = self.cohort_emb(cohort)   # B x 16
        return self.fc(torch.cat([z, c_emb], dim=-1)).squeeze(-1)  # B


# ── Cox partial log-likelihood loss ───────────────────────────────────────
def cox_loss(risk_scores, os_time, os_event):
    """
    Negative partial log-likelihood (Breslow approximation for ties).

    Args:
        risk_scores : (B,)  float — predicted log-risk (higher = more risk)
        os_time     : (B,)  float — survival time in days
        os_event    : (B,)  int   — 1=event observed, 0=censored

    Returns:
        scalar loss (mean over observed events in batch)

    How it works:
        For each patient i who experienced the event (os_event=1),
        the log-likelihood contribution is:
            risk_i - log( sum of exp(risk_j) for all j still at risk at time t_i )
        We want this to be large (patient with event has highest risk among
        those still alive), so we minimise the negative.
    """
    # Sort descending by time
    sort_idx    = torch.argsort(os_time, descending=True)
    risk_sorted = risk_scores[sort_idx]
    event_sorted = os_event[sort_idx].float()

    # Log cumulative sum of exp(risk) — the risk set denominator
    log_cumsum  = torch.logcumsumexp(risk_sorted, dim=0)

    # Per-event loss contribution
    uncensored  = event_sorted == 1
    if uncensored.sum() == 0:
        return torch.tensor(0.0, requires_grad=True, device=risk_scores.device)

    loss = -(risk_sorted[uncensored] - log_cumsum[uncensored]).mean()
    return loss

print('Shared components defined.')


# ── Model 1: Early Fusion ─────────────────────────────────────────────────

class EarlyFusionSurv(nn.Module):
    """
    Early Fusion: encode each modality → concatenate → MLP → Cox.

    Fusion: z = Concat(h_rna, h_cnv, h_mut)  ∈ R^384
    Then:  z = MLP(z)  384 → 128
    Then:  risk = CoxHead(z, cohort)

    All modalities treated equally — no explicit weighting.
    """
    def __init__(self, d_in=2000, d_emb=128, n_cohorts=5):
        super().__init__()
        self.enc_rna = ModalityEncoder(d_in, d_emb)
        self.enc_cnv = ModalityEncoder(d_in, d_emb)
        self.enc_mut = ModalityEncoder(d_in, d_emb)
        # Fusion MLP after concatenation
        self.fusion_mlp = nn.Sequential(
            nn.Linear(d_emb * 3, d_emb * 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(d_emb * 2, d_emb),
            nn.LayerNorm(d_emb),
        )
        self.cox = CoxHead(d_emb, n_cohorts)

    def forward(self, rna, cnv, mut, cohort):
        h_rna = self.enc_rna(rna)
        h_cnv = self.enc_cnv(cnv)
        h_mut = self.enc_mut(mut)
        z = self.fusion_mlp(torch.cat([h_rna, h_cnv, h_mut], dim=-1))
        return self.cox(z, cohort), None  # None = no alpha weights


# ── Model 2: Late Fusion ──────────────────────────────────────────────────

class LateFusionSurv(nn.Module):
    """
    Late Fusion: encode each modality → independent Cox prediction → average.

    Each modality produces its own risk score.
    Final risk = mean(risk_rna, risk_cnv, risk_mut).
    Trained end-to-end with a single Cox loss on the averaged risk.

    Preserves modality-specific representations but misses cross-modal
    feature interactions.
    """
    def __init__(self, d_in=2000, d_emb=128, n_cohorts=5):
        super().__init__()
        self.enc_rna = ModalityEncoder(d_in, d_emb)
        self.enc_cnv = ModalityEncoder(d_in, d_emb)
        self.enc_mut = ModalityEncoder(d_in, d_emb)
        self.cox_rna = CoxHead(d_emb, n_cohorts)
        self.cox_cnv = CoxHead(d_emb, n_cohorts)
        self.cox_mut = CoxHead(d_emb, n_cohorts)

    def forward(self, rna, cnv, mut, cohort):
        h_rna = self.enc_rna(rna)
        h_cnv = self.enc_cnv(cnv)
        h_mut = self.enc_mut(mut)
        r_rna = self.cox_rna(h_rna, cohort)
        r_cnv = self.cox_cnv(h_cnv, cohort)
        r_mut = self.cox_mut(h_mut, cohort)
        risk  = (r_rna + r_cnv + r_mut) / 3.0
        return risk, None


# ── Model 3: Attention-Weighted Fusion (Proposed) ─────────────────────────

class AttentionFusionSurv(nn.Module):
    """
    Attention-Weighted Fusion: learned scalar alpha per modality.

    Cross-modality attention (Equations 4–6 from the paper):
        e_m  = v^T · tanh(W_a · h_m + b_a)     # scalar score per modality
        α_m  = softmax(e_m)                     # normalised weight, sums to 1
        z    = Σ_m  α_m · h_m                   # weighted sum of embeddings

    Returns both the risk score and the alpha weights tensor.
    Alpha weights are interpretable: high α_m → modality m is most
    informative for this patient's risk prediction.
    """
    def __init__(self, d_in=2000, d_emb=128, n_cohorts=5):
        super().__init__()
        self.enc_rna = ModalityEncoder(d_in, d_emb)
        self.enc_cnv = ModalityEncoder(d_in, d_emb)
        self.enc_mut = ModalityEncoder(d_in, d_emb)

        # Attention scoring network (shared across modalities)
        # W_a: d_emb → d_emb, v: d_emb → 1
        self.W_a = nn.Linear(d_emb, d_emb, bias=True)
        self.v   = nn.Linear(d_emb, 1, bias=False)

        self.cox  = CoxHead(d_emb, n_cohorts)

    def forward(self, rna, cnv, mut, cohort):
        # Encode each modality: each h is (B, d_emb)
        h_rna = self.enc_rna(rna)
        h_cnv = self.enc_cnv(cnv)
        h_mut = self.enc_mut(mut)

        # Stack: (B, M=3, d_emb)
        H = torch.stack([h_rna, h_cnv, h_mut], dim=1)

        # Compute attention scores: e_m = v^T · tanh(W_a · h_m + b)
        # W_a applied across the modality dimension
        E = self.v(torch.tanh(self.W_a(H)))  # (B, M, 1)
        E = E.squeeze(-1)                    # (B, M)

        # Normalise to get alpha weights
        alpha = F.softmax(E, dim=-1)         # (B, M) — sums to 1 per patient

        # Weighted sum of modality embeddings
        z = (alpha.unsqueeze(-1) * H).sum(dim=1)  # (B, d_emb)

        risk = self.cox(z, cohort)
        return risk, alpha   # return alphas for interpretability


print('All three model architectures defined.')

# Quick sanity check — forward pass with dummy data
dummy_rna = torch.randn(4, 2000)
dummy_cnv = torch.randn(4, 2000)
dummy_mut = torch.zeros(4, 2000).bernoulli_(0.05)
dummy_coh = torch.randint(0, 5, (4,))

for ModelClass, name in [(EarlyFusionSurv, 'Early'), (LateFusionSurv, 'Late'), (AttentionFusionSurv, 'Attention')]:
    m = ModelClass()
    risk, alpha = m(dummy_rna, dummy_cnv, dummy_mut, dummy_coh)
    n_params = sum(p.numel() for p in m.parameters())
    print(f'{name:12s}: risk shape={tuple(risk.shape)}, alpha={alpha.shape if alpha is not None else None}, params={n_params:,}')