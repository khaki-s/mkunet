"""Fetch primary MICCAI pages and selected PDFs from the user's 29-paper list."""
import concurrent.futures
import csv
import hashlib
import json
import re
import subprocess
import urllib.request
from pathlib import Path
from html.parser import HTMLParser

OUT=Path(__file__).resolve().parent/'literature'
SOURCE=OUT.parents[1]/'reference/论文清单.csv'


class Text(HTMLParser):
    def __init__(self):super().__init__();self.parts=[];self.links=[]
    def handle_data(self,data):self.parts.append(data)
    def handle_starttag(self,tag,attrs):
        if tag=='a': self.links.extend(v for k,v in attrs if k=='href')


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0 research-audit'}),timeout=45).read()


def fetch(row):
    i=int(row['number']);record=dict(row);stem=f'miccai_{i:02d}'
    try:
        raw=get(row['info_url']);(OUT/f'{stem}.html').write_bytes(raw)
        parser=Text();parser.feed(raw.decode());text='\n'.join(t.strip() for t in parser.parts if t.strip())
        (OUT/f'{stem}.txt').write_text(text)
        record.update(page_fetched=True,page_sha256=hashlib.sha256(raw).hexdigest(),
            code_links=sorted(set(u for u in parser.links if any(d in u for d in ['github.com','gitlab','huggingface','anonymous.4open']))))
        if i in [2,8,9,15,19,20,25,27,29]:
            pdf=get(row['pdf_url']);p=OUT/f'{stem}.pdf';p.write_bytes(pdf)
            record['actual_pdf_sha256']=hashlib.sha256(pdf).hexdigest()
            record['pdf_matches_user_manifest']=record['actual_pdf_sha256']==row['sha256']
            subprocess.run(['pdftotext','-layout',str(p),str(OUT/f'{stem}_full.txt')],check=True)
            full=(OUT/f'{stem}_full.txt').read_text()
            record['pdf_code_links']=sorted(set(re.findall(r'https?://(?:github\.com|anonymous\.4open\.science|huggingface\.co)/[^\s)]+',full)))
    except Exception as e:record['fetch_error']=str(e)
    return record


def main():
    OUT.mkdir(exist_ok=True)
    rows=list(csv.DictReader(SOURCE.open(encoding='utf-8-sig')))
    assert len(rows)==29
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:records=list(ex.map(fetch,rows))
    (OUT/'miccai_29_verification.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')
    for r in records:print(r['number'],r.get('page_fetched',False),r.get('fetch_error',''),r.get('code_links'),r.get('pdf_code_links',[]),flush=True)


if __name__=='__main__':main()
