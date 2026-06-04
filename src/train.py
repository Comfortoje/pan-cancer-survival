def get_cindex_from_loader(model, loader, device):
    """
    Compute concordance index on a DataLoader.
    C-index = P(higher risk for patient who dies first).
    """
    model.eval()
    all_risk, all_time, all_event = [], [], []
    with torch.no_grad():
        for batch in loader:
            rna  = batch['rna'].to(device)
            cnv  = batch['cnv'].to(device)
            mut  = batch['mut'].to(device)
            coh  = batch['cohort'].to(device)
            risk, _ = model(rna, cnv, mut, coh)
            all_risk.append(risk.cpu())
            all_time.append(batch['os_time'])
            all_event.append(batch['os_event'])
    risks  = torch.cat(all_risk).numpy()
    times  = torch.cat(all_time).numpy()
    events = torch.cat(all_event).numpy()
    # lifelines concordance_index: higher score = higher risk, returns P(concordant)
    return concordance_index(times, -risks, events)


def train_model(model, train_dl, val_dl, model_name, n_epochs=100, patience=15, lr=1e-3):
    """
    Full training loop with early stopping.

    Saves best checkpoint (highest val C-index) to Drive.
    Returns: dict of training history (train_loss, val_cindex per epoch).
    """
    model = model.to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=n_epochs, eta_min=1e-5)

    best_val_ci = 0.0
    patience_counter = 0
    history = {'train_loss': [], 'val_cindex': []}
    ckpt_path = MODEL_DIR / f'{model_name}_best.pt'

    for epoch in range(1, n_epochs + 1):
        # ── Training ──────────────────────────────────────────────────────
        model.train()
        epoch_loss = 0.0
        n_batches  = 0
        for batch in train_dl:
            rna  = batch['rna'].to(device)
            cnv  = batch['cnv'].to(device)
            mut  = batch['mut'].to(device)
            coh  = batch['cohort'].to(device)
            os_t = batch['os_time'].to(device)
            os_e = batch['os_event'].to(device)

            optimiser.zero_grad()
            risk, _ = model(rna, cnv, mut, coh)
            loss = cox_loss(risk, os_t, os_e)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimiser.step()

            epoch_loss += loss.item()
            n_batches  += 1

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)

        # ── Validation ────────────────────────────────────────────────────
        val_ci = get_cindex_from_loader(model, val_dl, device)

        history['train_loss'].append(avg_loss)
        history['val_cindex'].append(val_ci)

        if val_ci > best_val_ci:
            best_val_ci = val_ci
            patience_counter = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_counter += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f'  [{model_name}] Epoch {epoch:3d} | '
                  f'loss={avg_loss:.4f} | val C-index={val_ci:.4f} | '
                  f'best={best_val_ci:.4f}')

        if patience_counter >= patience:
            print(f'  Early stopping at epoch {epoch}.')
            break

    # Load best weights
    model.load_state_dict(torch.load(ckpt_path))
    print(f'  {model_name}: best val C-index = {best_val_ci:.4f}')
    return model, history

print('Training utilities ready.')


# ── Check for NaNs in all input tensors ───────────────────────────────────
for cohort in ALL_COHORTS:
    if cohort not in cohort_data:
        continue
    d = cohort_data[cohort]
    rna_nan = np.isnan(d['X_rna']).sum()
    cnv_nan = np.isnan(d['X_cnv']).sum()
    mut_nan = np.isnan(d['X_mut']).sum()
    t_nan   = np.isnan(d['os_time']).sum()
    e_nan   = np.isnan(d['os_event'].astype(float)).sum()
    print(f"{cohort}: RNA={rna_nan} CNV={cnv_nan} MUT={mut_nan} "
          f"time={t_nan} event={e_nan} NaNs")


   # ── Strip NaNs from all cohort data ───────────────────────────────────────
for cohort in list(cohort_data.keys()):
    d = cohort_data[cohort]

    # Find patients with any NaN across all arrays
    rna_ok  = ~np.isnan(d['X_rna']).any(axis=1)
    cnv_ok  = ~np.isnan(d['X_cnv']).any(axis=1)
    mut_ok  = ~np.isnan(d['X_mut']).any(axis=1)
    time_ok = ~np.isnan(d['os_time'])

    clean = rna_ok & cnv_ok & mut_ok & time_ok

    before = d['n']
    cohort_data[cohort]['X_rna']    = d['X_rna'][clean]
    cohort_data[cohort]['X_cnv']    = d['X_cnv'][clean]
    cohort_data[cohort]['X_mut']    = d['X_mut'][clean]
    cohort_data[cohort]['os_time']  = d['os_time'][clean]
    cohort_data[cohort]['os_event'] = d['os_event'][clean]
    cohort_data[cohort]['patients'] = [p for p, k in
                                       zip(d['patients'], clean) if k]
    cohort_data[cohort]['n']        = int(clean.sum())

    print(f"{cohort}: {before} → {cohort_data[cohort]['n']} patients "
          f"({before - cohort_data[cohort]['n']} dropped)")

# Rebuild splits and dataloaders with clean data
splits = {}
for cohort, d in cohort_data.items():
    n   = d['n']
    idx = np.arange(n)
    train_idx, tmp_idx = train_test_split(idx, test_size=0.30, random_state=SEED)
    val_idx,  test_idx = train_test_split(tmp_idx, test_size=0.50, random_state=SEED)
    splits[cohort] = {'train': train_idx, 'val': val_idx, 'test': test_idx}
    print(f"{cohort}: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")

# Rebuild datasets and dataloaders
train_ds = MultiOmicsSurvivalDataset(cohort_data, splits, 'train')
val_ds   = MultiOmicsSurvivalDataset(cohort_data, splits, 'val')
test_ds  = MultiOmicsSurvivalDataset(cohort_data, splits, 'test')

train_dl = DataLoader(train_ds, batch_size=64, shuffle=True,
                      num_workers=2, pin_memory=True)
val_dl   = DataLoader(val_ds,   batch_size=64, shuffle=False,
                      num_workers=2, pin_memory=True)
test_dl  = DataLoader(test_ds,  batch_size=64, shuffle=False,
                      num_workers=2, pin_memory=True)

print(f"\nTrain: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
print("Ready to train — re-run the training cell.")


# ── Train all three models ─────────────────────────────────────────────────
# Models are saved to Drive so I can reload without retraining.

models = {}
histories = {}

model_configs = {
    'EarlyFusion'    : EarlyFusionSurv(),
    'LateFusion'     : LateFusionSurv(),
    'AttentionFusion': AttentionFusionSurv(),
}

for name, model in model_configs.items():
    ckpt = MODEL_DIR / f'{name}_best.pt'
    if ckpt.exists():
        print(f'{name}: checkpoint found, loading...')
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model = model.to(device)
        models[name] = model
        histories[name] = None
    else:
        print(f'\nTraining {name}...')
        model, hist = train_model(model, train_dl, val_dl, model_name=name)
        models[name] = model
        histories[name] = hist

print('\nAll models ready.')