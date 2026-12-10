"""Lexicon PDF -> data.js for the translator.

Usage:  py -3.14 tools/build.py "path/to/Lexicon.pdf"
Needs:  pip install pymupdf
"""
import json, os, re, sys, unicodedata
import pymupdf

# the PDF mixes look-alike characters; map them to the ones translate.js uses
FIX = str.maketrans({'′': 'ʼ', "'": 'ʼ', '’': 'ʼ', 'ǝ': 'ə', 'ɘ': 'ə', 'η': 'ŋ'})

def clean(s, word=False):
    s = ' '.join((s or '').split())
    if word: s = re.sub(r'([\u0300-\u036f]) ', r'\1', s)  # table extraction puts a space after combining marks
    return unicodedata.normalize('NFC', s.translate(FIX)) if word else s

def entries(pdf):
    out = []
    for page in pymupdf.open(pdf):
        for t in page.find_tables().tables:
            for row in t.extract():
                w, en, cls, *_rest, comments = row
                if not w or w.strip() == 'Word': continue  # header row
                out.append({'w': clean(w, True), 'en': clean(en), 'c': clean(cls).lower(), 'n': clean(comments)})
    return out

if __name__ == '__main__':
    lex = entries(sys.argv[1])
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, 'data.js'), 'w', encoding='utf8') as f:
        f.write('const LEXICON = ' + json.dumps(lex, ensure_ascii=False, indent=0) + ';\n')
    print(len(lex), 'entries -> data.js')
