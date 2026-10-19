"""Dataset adapters shared by the standalone LinearSVC notebooks.

Only passage text enters the model. Dataset metadata is retained for audits and
duplicate/prompt filtering. Actual file schemas are inspected at runtime.
"""
from pathlib import Path
import hashlib
import re
import unicodedata

import numpy as np
import pandas as pd


EXTERNAL_SOURCES = {
    'abdullah1afify/ntl-generations': {
        'files': ['ntl_generations.csv'],
        'hints': ['ntl-generations', 'extra-gpt-and-gemini-generations'],
    },
    'dophuchung/ntl-proxy-generations': {
        'files': ['ntl_proxy_generations.csv'],
        'hints': ['ntl-proxy-generations', 'free-proxy-generations'],
    },
    'seyitkaangunes/ntl-extra-api-passages': {
        'files': ['ntl_extra_passages_claude.csv'],
        'hints': ['ntl-extra-api-passages', 'extra-api-passages'],
    },
    'zbigniewkirchner/ntl-extra-gpt-passages': {
        'files': ['gen_passages.csv'],
        'hints': ['ntl-extra-gpt-passages', 'extra-gpt-gemini-passages'],
    },
    'prvsiyan/prvsiyans-extended-name-that-llm-dataset': {
        'files': ['passages_clean.csv'],
        'hints': ['prvsiyans-extended-name-that-llm-dataset', 'prvsiyans-extended'],
    },
}


def canonical_label(value, classes):
    if pd.isna(value):
        return None
    value = str(value).strip().lower().split('/')[-1]
    key = re.sub(r'[^a-z0-9]', '', value)
    lookup = {re.sub(r'[^a-z0-9]', '', c.lower()): c for c in classes}
    assert len(lookup) == len(classes), 'Ambiguous canonical labels.'
    return lookup.get(key)


def passage_fingerprint(text):
    text = unicodedata.normalize('NFKC', str(text)).strip()
    if text.startswith('**') and text.endswith('**'):
        text = text[2:-2].strip()
    # Conservative overlap key; raw passage formatting is preserved for features.
    return hashlib.sha256(re.sub(r'\s+', ' ', text).casefold().encode('utf-8')).hexdigest()


def external_header_inventory(roots):
    rows = []
    for root in roots:
        root = Path(root)
        paths = [root] if root.is_file() else sorted(root.rglob('*.csv')) if root.is_dir() else []
        for path in paths:
            if path.suffix.lower() != '.csv':
                continue
            try:
                columns = pd.read_csv(path, nrows=0).columns.tolist()
                rows.append(dict(file=str(path), columns=' | '.join(map(str, columns)), error=''))
            except Exception as exc:
                rows.append(dict(file=str(path), columns='', error=f'{type(exc).__name__}: {exc}'))
    return pd.DataFrame(rows, columns=['file', 'columns', 'error'])


def discover_external_files(roots, overrides=None):
    overrides = overrides or {}
    found = {source: [] for source in EXTERNAL_SOURCES}
    files = []
    for root in roots:
        root = Path(root)
        if root.is_file():
            files.append(root)
        elif root.is_dir():
            files.extend(p for p in root.rglob('*') if p.suffix.lower() in {'.csv', '.parquet'})
    files = sorted(set(p.resolve() for p in files))
    for source, spec in EXTERNAL_SOURCES.items():
        if source in overrides:
            values = overrides[source]
            values = [values] if isinstance(values, (str, Path)) else values
            found[source] = [Path(p) for p in values]
            if not all(p.is_file() for p in found[source]):
                raise FileNotFoundError(f'EXTERNAL_FILES override contains a missing file: {source}')
            continue
        for path in files:
            normalized_path = str(path).lower().replace('_', '-')
            if (path.name.lower() in spec['files']
                    or any(hint in normalized_path for hint in spec['hints'])):
                found[source].append(path)
    # A generic filename can otherwise be attributed to two datasets accidentally.
    owners = {}
    for source, paths in found.items():
        for path in paths:
            owners.setdefault(str(path.resolve()), []).append(source)
    ambiguous = {p: v for p, v in owners.items() if len(v) > 1}
    if ambiguous:
        raise ValueError(f'Ambiguous dataset filenames; set EXTERNAL_FILES explicitly: {ambiguous}')
    return found


def adapt_external_frame(frame, source, filename, classes, min_words=30, max_words=300):
    """Inspect aliases instead of assuming that all five CSV schemas are identical."""
    original_columns = list(frame.columns)
    frame = frame.copy()
    frame.columns = [re.sub(r'\s+', '_', str(c).strip().lower()) for c in frame.columns]
    if frame.columns.duplicated().any():
        raise ValueError(f'Duplicate normalized columns: {filename}')
    text_col = next((c for c in ['text', 'passage', 'response', 'generated_text',
                                'response_text', 'completion', 'output', 'content'] if c in frame), None)
    candidates = [c for c in ['model', 'label', 'model_name', 'author_model',
                              'source_model', 'generator', 'target'] if c in frame]
    mapped = {c: frame[c].map(lambda value: canonical_label(value, classes)) for c in candidates}
    label_col = max(candidates, key=lambda c: int(mapped[c].notna().sum())) if candidates else None
    if text_col is None or label_col is None or not mapped[label_col].notna().any():
        raise ValueError(f'No usable passage/author columns in {filename}: {original_columns}. '
                         'Set EXTERNAL_FILES to the passage file rather than a metadata file.')
    for other in candidates:
        both = mapped[other].notna() & mapped[label_col].notna()
        if not mapped[other][both].equals(mapped[label_col][both]):
            raise ValueError(f'Conflicting author columns {other}/{label_col} in {filename}')
    valid = frame[text_col].notna() & mapped[label_col].notna()
    unknown_labels = sorted(frame.loc[mapped[label_col].isna(), label_col].dropna().astype(str).unique())
    finish_columns = [c for c in ['finish_reason', 'finish', 'stop_reason'] if c in frame]
    for column in finish_columns:
        completed = frame[column].astype(str).str.strip().str.lower().isin(
            ['stop', 'eos', 'end_turn', 'completed', 'complete', 'success', 'finished'])
        valid &= completed
    text = frame[text_col].fillna('').astype(str).str.strip()
    valid &= text.str.split().str.len().between(min_words, max_words)
    prompt_col = next((c for c in ['prompt_id', 'question_id', 'prompt_idx'] if c in frame), None)
    prompt_text_col = next((c for c in ['prompt', 'prompt_text', 'question'] if c in frame), None)
    result = pd.DataFrame({'text': text, 'model': mapped[label_col]})
    result['source'] = source
    result['source_file'] = str(filename)
    result['prompt_id'] = frame[prompt_col].fillna('').astype(str).str.strip() if prompt_col else ''
    result['prompt_text'] = frame[prompt_text_col].fillna('').astype(str) if prompt_text_col else ''
    result = result.loc[valid].reset_index(drop=True)
    result['text_hash'] = result.text.map(passage_fingerprint)
    result['prompt_key'] = [
        'text:' + passage_fingerprint(prompt) if prompt.strip()
        else source + '::' + pid if pid else 'unknown:' + text_hash
        for prompt, pid, text_hash in zip(result.prompt_text, result.prompt_id, result.text_hash)]
    audit = dict(source=source, file=str(filename), columns=' | '.join(map(str, original_columns)),
        text_column=text_col, label_column=label_col, prompt_column=prompt_col,
        finish_columns=' | '.join(finish_columns), raw_rows=len(frame), schema_filtered_rows=len(result),
        unknown_labels=' | '.join(unknown_labels))
    return result, audit


def load_external_data(train, roots, classes, overrides=None, require_all=True,
                       min_words=30, max_words=300, exclude_matching_prompt_ids=True):
    discovered = discover_external_files(roots, overrides)
    print('External passage files:')
    for source, paths in discovered.items():
        print(' ', source, ':', [str(p) for p in paths] or 'NOT FOUND')
    missing = [source for source, paths in discovered.items() if not paths]
    if missing and require_all:
        raise FileNotFoundError('Missing requested external sources: ' + ', '.join(missing)
            + '. Attach the datasets or set EXTERNAL_FILES to their passage files. '
              'EXTERNAL_ROOTS controls discovery; REQUIRE_ALL_EXTERNAL_SOURCES=False permits a subset.')
    parts, audits = [], []
    for source, paths in discovered.items():
        for path in paths:
            frame = pd.read_parquet(path) if path.suffix.lower() == '.parquet' else pd.read_csv(path)
            column_keys = {re.sub(r'\s+', '_', str(c).strip().lower()) for c in frame.columns}
            text_fields = {'text', 'passage', 'response', 'generated_text', 'response_text', 'completion', 'output', 'content'}
            label_fields = {'model', 'label', 'model_name', 'author_model', 'source_model', 'generator', 'target'}
            if not (column_keys & text_fields and column_keys & label_fields):
                audits.append(dict(source=source, file=str(path), columns=' | '.join(map(str, frame.columns)),
                    text_column=None, label_column=None, raw_rows=len(frame), schema_filtered_rows=0,
                    status='Skipped metadata file: no passage/author column pair'))
                continue
            part, audit = adapt_external_frame(frame, source, path, classes, min_words, max_words)
            audit['status'] = 'Adapted'
            parts.append(part)
            audits.append(audit)
    usable_sources = {part.source.iloc[0] for part in parts if len(part)}
    if require_all and set(discovered)-usable_sources:
        print(pd.DataFrame(audits).to_string(index=False))
        raise ValueError('No usable completed passages for sources: ' + ', '.join(set(discovered)-usable_sources))
    columns = ['text', 'model', 'source', 'source_file', 'prompt_id', 'prompt_text', 'text_hash', 'prompt_key']
    external = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)
    before = len(external)
    official_hashes = set(train.text.map(passage_fingerprint))
    overlap = external.text_hash.isin(official_hashes)
    # Remove the entire identified external prompt group if one answer overlaps train.
    blocked_groups = set(external.loc[overlap, 'prompt_key'])
    official_prompt_ids = set(train.prompt_id.astype(str).str.strip())
    pid_overlap = external.prompt_id.ne('') & external.prompt_id.isin(official_prompt_ids)
    if exclude_matching_prompt_ids:
        blocked_groups.update(external.loc[pid_overlap, 'prompt_key'])
    conflict = external.groupby('text_hash').model.transform('nunique').gt(1)
    counts = dict(schema_accepted=before, direct_official_duplicates=int(overlap.sum()),
                  raw_prompt_id_matches=int(pid_overlap.sum()), conflicting_external_labels=int(conflict.sum()))
    external = external.loc[~overlap & ~conflict & ~external.prompt_key.isin(blocked_groups)].copy()
    pre_dedup = len(external)
    external = external.drop_duplicates('text_hash').reset_index(drop=True)
    counts.update(duplicate_external_passages=pre_dedup-len(external), kept_rows=len(external),
        known_prompt_rows=int(external.prompt_id.ne('').sum()),
        evaluation_note='Official prompt folds; external/official text overlap and identified prompt overlap removed. '
        'Different external prompt IDs can still refer to the same unseen question; semantic disjointness is not proven.')
    audit_frame = pd.DataFrame(audits)
    if not audit_frame.empty:
        kept = external.groupby('source_file').size()
        audit_frame['kept_rows'] = audit_frame.file.map(kept).fillna(0).astype(int)
        print(audit_frame[['source', 'text_column', 'label_column', 'raw_rows', 'kept_rows']].to_string(index=False))
    print('External filtering:', counts)
    if parts and external.empty:
        raise ValueError('No external passages survived filtering. Inspect schemas and prompt-ID matches; '
                         'independent prompt ID namespaces can collide. Only set '
                         'EXCLUDE_MATCHING_OFFICIAL_PROMPT_IDS=False after checking their provenance.')
    return external, audit_frame, counts


def external_sample_weights(official_y, external_y, share=0.5, mode='source_share'):
    """Keep total loss weight equal to the official sample count for comparable C."""
    official_y, external_y = np.asarray(official_y), np.asarray(external_y)
    if not len(external_y):
        return np.ones(len(official_y), dtype=float)
    assert 0 < share < 1 and mode in {'source_share', 'pooled_balanced'}
    if mode == 'pooled_balanced':
        labels = np.r_[official_y, external_y]
        counts = pd.Series(labels).value_counts()
        return np.array([len(official_y)/(len(counts)*counts[c]) for c in labels], dtype=float)
    n_off = pd.Series(official_y).value_counts()
    n_ext = pd.Series(external_y).value_counts()
    if not set(n_ext.index) <= set(n_off.index):
        raise ValueError('External labels are absent from the official fitting fold.')
    a = np.array([1-share if n_ext.get(c, 0) else 1.0 for c in official_y])
    b = np.array([share*n_off[c]/n_ext[c] for c in external_y])
    return np.r_[a, b]


STYLE_FUNCTION_WORDS = set(('a an the and or but if while although because as so than that which who whom '
    'whose this these those it its they them their theirs he him his she her hers we us our ours you your '
    'yours i me my mine in on at to from with without for of by over under between through into about is '
    'are was were be been being have has had do does did can could will would shall should may might must '
    'not no nor all any some each every both either neither other another such only also just very too '
    'more most less least here there when where why how what whether then now still yet even much many '
    'few little').split())


def shape_view(text):
    # Preserve word length, capitalization, whitespace, and punctuation; mask content.
    return ''.join('X' if c.isupper() else 'x' if c.isalpha() else '0' if c.isdigit() else c for c in str(text))


def function_view(text):
    return ' '.join(word.lower() if word.lower() in STYLE_FUNCTION_WORDS or not word.isalnum()
                    else 'CONTENT' for word in re.findall(r'\w+|[^\w\s]', str(text)))
