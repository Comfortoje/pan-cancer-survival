def load_rnaseq_dir(directory):
    """
    Load TCGA STAR-counts TSV files (augmented_star_gene_counts format).

    File structure:
        Line 0  : # comment — skip
        Lines 1 : header row
        Lines 2-5: N_unmapped, N_multimapping, N_noFeature, N_ambiguous — skip
        Line 6+ : ENSG gene rows with columns:
                  gene_id | gene_name | gene_type | unstranded | stranded_first
                  | stranded_second | tpm_unstranded | fpkm_unstranded | fpkm_uq_unstranded

    We use: gene_name (col 1) as index, fpkm_uq_unstranded (col 8) as value.
    Output: genes x samples DataFrame, values = log2(fpkm_uq + 1).
    Patient barcode extracted from filename parent folder name (UUID),
    so we use the GDC case metadata to map UUID → barcode (see below).
    """
    import glob, re

    files = glob.glob(str(Path(directory) / '**' / '*.tsv'), recursive=True)
    if not files:
        print(f"  WARNING: no TSV files found in {directory}")
        return pd.DataFrame()

    frames = []
    skip_rows = {'N_unmapped', 'N_multimapping', 'N_noFeature', 'N_ambiguous'}

    for fp in files:
        try:
            df = pd.read_csv(
                fp, sep='\t',
                comment='#',          # skip the # gene-model line
                header=0,             # line 1 is the real header
                low_memory=False
            )
            # Drop the 4 summary rows
            df = df[~df['gene_id'].isin(skip_rows)]

            # Use gene_name as index, fpkm_uq_unstranded as values
            df = df[['gene_name', 'fpkm_uq_unstranded']].copy()
            df = df.dropna(subset=['gene_name'])
            df = df.set_index('gene_name')

            # Deduplicate gene names (keep first)
            df = df[~df.index.duplicated(keep='first')]

            # Extract patient barcode from filename
            # Filename format: XXXX.rna_seq.augmented_star_gene_counts.tsv
            # Barcode is NOT in filename — extract from parent directory structure
            # GDC stores as: .../UUID/filename.tsv
            # We use the filename itself which contains partial barcode sometimes,
            # otherwise fall back to using file UUID as temp ID (mapped below)
            fname = Path(fp).name

            # Try to extract TCGA barcode from filename (TCGA-XX-XXXX pattern)
            match = re.search(r'(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})', fname)
            if match:
                barcode = match.group(1)
            else:
                # Use parent folder UUID as placeholder — will remap below
                barcode = Path(fp).parent.name

            df.columns = [barcode]
            frames.append(df)

        except Exception as e:
            print(f"  Could not read {Path(fp).name}: {e}")
            continue

    if not frames:
        return pd.DataFrame()

    expr = pd.concat(frames, axis=1)
    expr = expr.loc[~expr.index.duplicated(keep='first')]
    expr = np.log2(expr.astype(float) + 1)
    return expr


def remap_uuids_to_barcodes(expr_df, cohort):
    """
    Map UUID column names → TCGA patient barcodes via GDC API.
    Uses POST requests in batches of 50 to avoid URL length limits.
    """
    sample_col = expr_df.columns[0]
    if not re.match(r'^[0-9a-f]{8}-[0-9a-f]{4}', sample_col):
        return expr_df  # already barcodes, nothing to do

    print(f"  {cohort}: remapping {len(expr_df.columns)} UUIDs to barcodes...")

    uuid_list = expr_df.columns.tolist()
    uuid_to_barcode = {}
    batch_size = 50

    for i in range(0, len(uuid_list), batch_size):
        batch = uuid_list[i : i + batch_size]
        payload = {
            'filters': json.dumps({
                'op': 'in',
                'content': {'field': 'file_id', 'value': batch}
            }),
            'fields': 'file_id,cases.submitter_id',
            'format': 'JSON',
            'size': str(len(batch))
        }
        try:
            # POST avoids URL length limits entirely
            r = requests.post(GDC_FILES, data=payload, timeout=60)
            r.raise_for_status()
            hits = r.json()['data']['hits']
            for h in hits:
                fid     = h.get('file_id', '')
                cases   = h.get('cases', [{}])
                barcode = cases[0].get('submitter_id', '')[:12] if cases else ''
                if fid and barcode:
                    uuid_to_barcode[fid] = barcode
        except Exception as e:
            print(f"    Batch {i//batch_size + 1} failed: {e}")
            continue

    # Remap columns — keep UUID for any that didn't resolve
    expr_df.columns = [uuid_to_barcode.get(c, c) for c in expr_df.columns]
    mapped = sum(1 for c in expr_df.columns if c.startswith('TCGA'))
    print(f"  Mapped {mapped}/{len(expr_df.columns)} columns to TCGA barcodes")
    return expr_df


# ── Re-run the reload loop with the fixed remap function ──────────────────
print("Reloading RNA-seq with fixed UUID remapping...\n")

for cohort in NEW_COHORTS:
    cache = PROC_DIR / f'{cohort}_expr_raw.csv'

    print(f"Loading {cohort}...")
    expr = load_rnaseq_dir(RAW_DIR / cohort / 'rnaseq')

    if expr.empty:
        print(f"  ERROR: empty dataframe — check files in {RAW_DIR / cohort / 'rnaseq'}")
        continue

    expr = remap_uuids_to_barcodes(expr, cohort)

    # Standardise to 12-char barcodes, drop duplicates
    expr.columns = expr.columns.str[:12]
    expr = expr.loc[:, ~expr.columns.duplicated(keep='first')]

    expr_dfs[cohort] = expr
    expr.to_csv(cache)
    print(f"  {cohort}: {expr.shape} — saved to cache")
    print(f"  Sample barcodes: {expr.columns[:3].tolist()}\n")

