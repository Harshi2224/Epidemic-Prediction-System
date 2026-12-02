"""Updates run_live_ingestion_pipeline.py to filter invariant spatial features from XAI."""
with open('scripts/run_live_ingestion_pipeline.py', 'r', encoding='utf-8') as f:
    text = f.read()

# Replace ranked logic
old_ranked = '''        # Factor explanations (XAI)
        ranked = np.argsort(-attr_mean[i])
        top1_feat = FEATURE_NAMES[ranked[0]]
        top1_attr = float(attr_mean[i, ranked[0]])
        top1_std = float(attr_std[i, ranked[0]])
        top2_feat = FEATURE_NAMES[ranked[1]]
        top2_attr = float(attr_mean[i, ranked[1]])
        top3_feat = FEATURE_NAMES[ranked[2]]
        top3_attr = float(attr_mean[i, ranked[2]])'''

new_ranked = '''        # Factor explanations (XAI) - Mask out invariant spatial geometry (area, coords)
        # to ensure actionable clinical/epidemiological factors are highlighted
        ACTIONABLE_INDICES = [idx for idx in range(len(FEATURE_NAMES)) if idx not in (0, 1, 2)]
        ranked = sorted(ACTIONABLE_INDICES, key=lambda idx: -attr_mean[i, idx])
        top1_feat = FEATURE_NAMES[ranked[0]]
        top1_attr = float(attr_mean[i, ranked[0]])
        top1_std = float(attr_std[i, ranked[0]])
        top2_feat = FEATURE_NAMES[ranked[1]]
        top2_attr = float(attr_mean[i, ranked[1]])
        top3_feat = FEATURE_NAMES[ranked[2]]
        top3_attr = float(attr_mean[i, ranked[2]])'''

if old_ranked in text:
    text = text.replace(old_ranked, new_ranked)
    with open('scripts/run_live_ingestion_pipeline.py', 'w', encoding='utf-8') as f:
        f.write(text)
    print("Filtered invariant spatial features from XAI attributions successfully!")
else:
    print("Target block not matched exactly.")
