"""Fixed source-cleaning ablations. Never modifies original data."""
import re
import pandas as pd

MODES = ('p0_baseline', 'p1_anonymization', 'p2_extended_cleaning')
SOURCE_PATTERNS = {
    'Reuters': r'Reuters', 'Associated Press': r'Associated Press|(?-i:AP)',
    'Agence France-Presse': r'Agence France[- ]Presse|(?-i:AFP)',
    'United Press International': r'United Press International|(?-i:UPI)',
    'TASS': r'(?-i:TASS)', 'Xinhua': r'Xinhua', 'Bloomberg': r'Bloomberg',
    'CNN': r'(?-i:CNN)', 'BBC': r'(?-i:BBC)', 'Fox News': r'Fox News',
    'NBC News': r'NBC News', 'ABC News': r'ABC News', 'CBS News': r'CBS News',
    'MSNBC': r'(?-i:MSNBC)', 'The Guardian': r'The Guardian',
    'New York Times': r'(?:The )?New York Times',
    'Washington Post': r'(?:The )?Washington Post', 'Breitbart': r'Breitbart',
    'HuffPost': r'HuffPost|(?:The )?Huffington Post', 'Al Jazeera': r'Al Jazeera',
}
MEDIA_RE = re.compile(r'(?<!\w)(?:' + '|'.join('(?:'+v+')' for v in SOURCE_PATTERNS.values()) + r')(?!\w)', re.I)
URL_RE = re.compile(r'https?://\S+|www\.\S+', re.I)
# Only remove a leading dateline if a known media name appears inside parentheses.
DATELINE_RE = re.compile(r'^\s*[^()\n]{0,80}\((?P<source>[^()\n]{1,80})\)\s*[-–—:]\s*')
# Conservative, anchored metadata rules; do not strip arbitrary prose containing "reporting".
EDITORIAL_RE = re.compile(r'(?im)^\s*(?:reporting by|additional reporting by|editing by|written by|copyright\s+|©\s*|all rights reserved\b)[^\n]*$')
TRAILING_CREDIT_RE = re.compile(r'(?i)\s*\(\s*(?:additional reporting by|reporting by|editing by|writing by)\b[^()]{0,400}\)\s*$')

def clean(text, mode):
    if mode not in MODES: raise ValueError(mode)
    text = '' if pd.isna(text) else str(text)
    if mode == 'p1_anonymization':
        text = MEDIA_RE.sub('[SOURCE]', text)
    elif mode == 'p2_extended_cleaning':
        m = DATELINE_RE.match(text)
        if m and MEDIA_RE.search(m['source']): text = text[m.end():]
        text = EDITORIAL_RE.sub(' ', text)
        text = TRAILING_CREDIT_RE.sub(' ', text)
        text = URL_RE.sub(' ', text)
        text = MEDIA_RE.sub(' ', text)
    return re.sub(r'\s+', ' ', text).strip()

def prepare(df, mode):
    out = df[['row_id','title','text']].copy()
    if 'label' in df: out['label'] = df['label'].astype(int).values
    out['title_raw'] = out.pop('title').map(lambda s: clean(s,mode))
    out['text_raw'] = out.pop('text').map(lambda s: clean(s,mode))
    out['content'] = out.title_raw.str.lower() + ' . ' + out.text_raw.str.lower()
    return out
