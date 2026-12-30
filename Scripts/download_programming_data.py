import argparse
import ast
import collections
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import ssl
import tempfile
import unicodedata
import urllib.request
import warnings

REPOSITORY = 'glaiveai/glaive-code-assistant-v2'
REVISION = 'cf9b79f2cd8324c2f6a25f5db147a943f86f4bcd'
DIGEST = '1f4d16fe25ec588757d6fb1fc672aa440566b73e1e7a4f6038e0bc8ade148418'
BASE = f'https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}'
ALIASES = {'python':'Python','py':'Python','cpp':'C++','c++':'C++','c':'C',
           'javascript':'JavaScript','js':'JavaScript','typescript':'TypeScript','ts':'TypeScript',
           'java':'Java','csharp':'C#','c#':'C#','go':'Go','golang':'Go','rust':'Rust',
           'sql':'SQL','mysql':'SQL','postgresql':'SQL','php':'PHP','ruby':'Ruby',
           'swift':'Swift','kotlin':'Kotlin'}
EXCLUDED = re.compile(r'crypt|\brsa\b|\baes\b|\bsha[ -]?\d*\b|diffie|elliptic|discrete\s+log|factoriz|factoris|\bprime\b|\bgcd\b|password|\bhash|malware|keylog|ransom|exploit|shellcode|sql\s+injection|brute.?force|crack|bypass|private\s+key|secret\s+key|human.?eval|\bmbpp\b', re.I)
SECRET = re.compile(r'AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{24,}|-----BEGIN .*PRIVATE KEY-----')
FENCES = re.compile(r'```([^\n`]*)\n(.*?)```', re.S)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def normalize(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', text)).strip().casefold()

def prepare(source, destination, per_language_mib):
    payload = source.read_bytes()
    if sha(payload) != DIGEST:
        raise ValueError('Quelldatei stimmt nicht mit der festgelegten SHA256 ueberein.')
    warnings.filterwarnings('ignore', category=SyntaxWarning)
    rows = json.loads(payload)
    del payload
    random.Random(20261230).shuffle(rows)
    destination.mkdir(parents=True, exist_ok=True)
    buckets = collections.defaultdict(list)
    sizes = collections.Counter()
    rejected = collections.Counter()
    seen_questions, seen_answers = set(), set()
    for row in rows:
        question = row.get('question', '').strip().replace('\r\n', '\n')
        answer = row.get('answer', '').strip().replace('\r\n', '\n')
        text = f'Frage: {question}\nAntwort: {answer}\n\n'
        if not (20 <= len(question) <= 1800 and 80 <= len(answer) <= 6000):
            rejected['length'] += 1
            continue
        if EXCLUDED.search(text) or SECRET.search(text):
            rejected['excluded_topics_or_secrets'] += 1
            continue
        if any(ord(c) < 32 and c not in '\n\t' for c in text) or '\ufffd' in text:
            rejected['encoding'] += 1
            continue
        if text.count('```') % 2:
            rejected['unclosed_fence'] += 1
            continue
        blocks = [(ALIASES.get(tag.strip().lower()), code.strip()) for tag, code in FENCES.findall(answer)]
        recognized = [(lang, code) for lang, code in blocks if lang and len(code) >= 20]
        if not recognized:
            rejected['no_supported_tagged_code'] += 1
            continue
        lang = max(recognized, key=lambda x:len(x[1]))[0]
        python_blocks = [code for language, code in recognized if language == 'Python']
        try:
            for code in python_blocks:
                ast.parse(code)
        except (SyntaxError, ValueError):
            rejected['python_syntax'] += 1
            continue
        if any('...' in code or 'YOUR_API_KEY' in code for _, code in recognized):
            rejected['incomplete_example'] += 1
            continue
        qid = sha(normalize(question).encode())
        aid = sha(normalize(answer).encode())
        if qid in seen_questions or aid in seen_answers:
            rejected['duplicate_question_or_answer'] += 1
            continue
        size = len(text.encode())
        if sizes[lang] + size > per_language_mib * 1024 * 1024:
            rejected['language_budget'] += 1
            continue
        seen_questions.add(qid)
        seen_answers.add(aid)
        sizes[lang] += size
        split = 'validation' if int(qid[:8], 16) % 100 < 3 else 'training'
        buckets[split].append(dict(id=qid,language=lang,question=question,answer=answer))
    summary = {}
    for split in ('training', 'validation'):
        records = buckets[split]
        random.Random(73 if split == 'training' else 91).shuffle(records)
        path = destination / (split + '.txt')
        temporary = path.with_suffix('.txt.tmp')
        counts = collections.Counter()
        with temporary.open('w', encoding='utf-8', newline='\n') as stream, gzip.open(destination/(split+'.jsonl.gz'), 'wt', encoding='utf-8') as details:
            for record in records:
                stream.write(f"Frage: {record['question']}\nAntwort: {record['answer']}\n\n")
                details.write(json.dumps(record, ensure_ascii=False)+'\n')
                counts[record['language']] += 1
        temporary.replace(path)
        summary[split] = dict(examples=len(records),bytes=path.stat().st_size,sha256=sha(path.read_bytes()),languages=dict(sorted(counts.items())))
    manifest = dict(source=REPOSITORY,revision=REVISION,source_sha256=DIGEST,license='Apache-2.0',
                    synthetic=True,explanation_language='predominantly English',per_language_mib=per_language_mib,
                    split_method='3 percent by normalized question SHA256; exact normalized questions and answers deduplicated globally',
                    checks=['UTF-8/control characters','length bounds','closed code fences','recognized programming language',
                            'Python fenced code parsed with ast.parse','incomplete examples removed','excluded-topic and secret-pattern filter'],
                    limitations=['No semantic correctness guarantee','No execution of downloaded code','No near-duplicate guarantee','Other languages not compiler-checked',
                                 'Random token windows in the trainer can cross example boundaries; this is mixed continued pretraining, not answer-masked SFT'],
                    rejected=dict(rejected),files=summary)
    (destination/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path)
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'Data/Programming')
    parser.add_argument('--per-language-mib',type=int,default=12)
    args=parser.parse_args()
    if args.per_language_mib <= 0:
        parser.error('Groesse muss positiv sein.')
    for filename in ('training.txt','validation.txt','manifest.json'):
        if (args.output/filename).exists():
            parser.error('Ziel existiert bereits. Anderen Ausgabeordner waehlen.')
    context=ssl.create_default_context(cafile='/etc/ssl/cert.pem')
    with tempfile.TemporaryDirectory(prefix='phenex-programming-') as directory:
        source=args.source or Path(directory)/'source.json'
        if not args.source:
            with urllib.request.urlopen(BASE+'/glaive_code_assistant_v2.json',context=context) as remote, source.open('wb') as local:
                while block := remote.read(1024*1024):local.write(block)
        prepare(source,args.output,args.per_language_mib)
        for filename,url in [('SOURCE_CARD.md', BASE+'/README.md'),('LICENSE.txt','https://www.apache.org/licenses/LICENSE-2.0.txt')]:
            with urllib.request.urlopen(url,context=context) as remote:
                (args.output/filename).write_bytes(remote.read())

if __name__ == '__main__':
    main()
