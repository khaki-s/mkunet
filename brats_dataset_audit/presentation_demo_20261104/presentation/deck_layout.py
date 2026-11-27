"""Editable OOXML slides and matching local previews, using one layout model.

Uses the project's existing native OOXML writer. PDF previews rasterize these
same layout commands; they are not an independent PowerPoint rendering.
"""
from pathlib import Path
import json
import re
import zipfile
import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw, ImageFont, JpegImagePlugin
from pptx_writer import NativeSlide, write_pptx

W, H, DPI = 13.333333, 7.5, 144
NAVY, TEAL, ORANGE = '142B44', '007D85', 'BD6234'
INK, MUTED, LIGHT, LINE = '23384B', '5A6D80', 'F2F6F9', 'DBE4EB'
FONT = '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
LATIN = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
SLIDES = []
NUMBER_OFFSET = 0


def font(size, latin=False):
    return ImageFont.truetype(LATIN if latin else FONT, max(1, round(size * DPI / 72)))


def text_width(text, size):
    cjk, latin = font(size), font(size, True)
    return sum((latin if ord(c) < 0x3000 else cjk).getlength(c) for c in text)


def wrapped(text, size, width):
    limit = width * DPI - 5
    lines = []
    for source in str(text).split('\n'):
        if not source:
            lines.append('')
            continue
        current = ''
        for char in source:
            if current and text_width(current + char, size) > limit:
                lines.append(current.rstrip())
                current = char.lstrip()
            else:
                current += char
        lines.append(current.rstrip())
    return '\n'.join(lines)


class Slide:
    def __init__(self, title, section, notes='', source=''):
        self.native = NativeSlide(title, notes)
        self.title, self.section, self.source = title, section, source
        self.ops = []
        self.records = []
        SLIDES.append(self)
        self.number = NUMBER_OFFSET + len(SLIDES)
        self.rect(0, 0, W, .10, TEAL)
        self.text(.42, .25, 12.4, .23, section.upper(), 10, TEAL, True)
        self.text(.42, .69, 12.45, .71, title, 27, NAVY, True)
        self.rect(.42, 7.08, 12.48, .012, LINE)
        self.text(.42, 7.19, 11.9, .22, source or 'BraTS2021 · 320 train / 80 val / 100 test · 2026-11-04', 8.5, MUTED)
        self.text(12.45, 7.15, .45, .27, f'{self.number:02d}', 11, TEAL, True)

    def rect(self, x, y, w, h, fill, line=None):
        self.native.rect(x, y, w, h, fill, line)
        self.ops.append(('rect', (x, y, w, h, fill, line)))

    def text(self, x, y, w, h, text, size=19, color=INK, bold=False, wrap=True):
        text = wrapped(text, size, w) if wrap else str(text)
        lines = text.split('\n')
        needed = (len(lines) * size * 1.15 + 3) / 72
        if needed > h + .035:
            raise ValueError(f'Slide {self.number} text overflow ({needed:.2f}>{h}): {text[:100]}')
        if x < 0 or y < 0 or x+w > W+.02 or y+h > H+.02:
            raise ValueError(f'Slide {self.number} object outside slide')
        self.native.text(x, y, w, h, text, size, color, bold)
        self.ops.append(('text', (x, y, w, h, text, size, color, bold)))
        self.records.append({'text': text, 'box': [x,y,w,h], 'font':size})

    def picture(self, x, y, w, h, path):
        im = Image.open(path)
        ratio = min(w/im.width, h/im.height)
        nw, nh = im.width * ratio, im.height * ratio
        x, y = x+(w-nw)/2, y+(h-nh)/2
        self.native.picture(x, y, nw, nh, path)
        self.ops.append(('picture', (x,y,nw,nh,str(path))))

    def panel(self, x, y, w, h, title, body, accent=TEAL, size=19):
        self.rect(x,y,w,h,LIGHT)
        self.rect(x,y,.045,h,accent)
        self.text(x+.18,y+.15,w-.36,.45,title,20,accent,True)
        self.text(x+.18,y+.77,w-.36,h-.91,body,size)

    def banner(self, text, y=6.37, color=TEAL):
        self.rect(.42,y,12.48,.50,LIGHT)
        self.text(.59,y+.09,12.1,.33,text,15,color,True)

    def bullets(self, items, y=1.68, size=21, row=.99):
        for i, item in enumerate(items):
            self.text(.48,y+i*row,.35,.37,f'{i+1}',17,TEAL,True)
            self.text(.95,y+i*row,11.88,row-.15,item,size)

    def table(self, headers, rows, widths, y=1.64, row_h=.66, font_size=17, highlights=()):
        x0=.44
        self.rect(x0,y,sum(widths),row_h,NAVY)
        x=x0
        for h,w in zip(headers,widths):
            self.text(x+.10,y+.13,w-.2,row_h-.16,h,font_size,'FFFFFF',True)
            x+=w
        for i,row in enumerate(rows):
            yy=y+(i+1)*row_h
            bg='E5F3F1' if i in highlights else (LIGHT if i%2==0 else 'FFFFFF')
            self.rect(x0,yy,sum(widths),row_h,bg)
            x=x0
            for j,(t,w) in enumerate(zip(row,widths)):
                self.text(x+.10,yy+.13,w-.2,row_h-.16,str(t),font_size,TEAL if i in highlights else INK,i in highlights)
                x+=w

    def flow(self, boxes, y=2.1, width=2.55, gap=.40, h=1.6):
        total=len(boxes)*width+(len(boxes)-1)*gap
        x=(W-total)/2
        for i,(head,body) in enumerate(boxes):
            self.panel(x,y,width,h,head,body,size=16)
            if i<len(boxes)-1:
                self.text(x+width+.07,y+h/2-.2,gap-.1,.5,'→',19,TEAL,True)
            x+=width+gap

    def render(self):
        im=Image.new('RGB',(round(W*DPI),round(H*DPI)),'white')
        d=ImageDraw.Draw(im)
        for kind,args in self.ops:
            if kind=='rect':
                x,y,w,h,fill,line=args
                d.rectangle((round(x*DPI),round(y*DPI),round((x+w)*DPI),round((y+h)*DPI)),fill='#'+fill,outline=('#'+line) if line else None)
            elif kind=='text':
                x,y,w,h,text,size,color,bold=args
                f,latin=font(size),font(size,True)
                for k,line in enumerate(text.split('\n')):
                    xx=x*DPI
                    yy=y*DPI+k*size*DPI/72*1.15
                    for char in line:
                        face=latin if ord(char)<0x3000 else f
                        # Fixed baseline keeps Latin and Chinese aligned.
                        d.text((round(xx),round(yy+size*DPI/72*.90)),char,font=face,fill='#'+color,anchor='ls',stroke_width=0)
                        xx+=face.getlength(char)
            else:
                x,y,w,h,path=args
                pic=Image.open(path).convert('RGB').resize((round(w*DPI),round(h*DPI)),Image.Resampling.LANCZOS)
                im.paste(pic,(round(x*DPI),round(y*DPI)))
        return im


def export(out_dir, basename, title, date='2026-11-04'):
    out_dir=Path(out_dir)
    out_dir.mkdir(parents=True,exist_ok=True)
    previews=out_dir/'slide_previews'
    previews.mkdir(exist_ok=True)
    ppt=out_dir/(basename+'.pptx')
    write_pptx(ppt,[s.native for s in SLIDES],title)
    rendered=[]
    transcript=[f'# {title}\n\n生成日期：{date}。PPT正文可编辑；PDF/PNG按同一布局定义生成，不是独立Office渲染。\n']
    for s in SLIDES:
        im=s.render()
        im.save(previews/f'{s.number:02d}.png')
        rendered.append(im)
        transcript.append(f'\n## {s.number:02d} {s.title}\n\n'+s.native.notes+'\n\n幻灯片可见文字：\n\n'+'\n\n'.join(r['text'] for r in s.records[4:]))
    rendered[0].save(out_dir/(basename+'.pdf'),save_all=True,append_images=rendered[1:],resolution=DPI)
    thumbw,thumbh=480,270
    for part,start in enumerate(range(0,len(rendered),12),1):
        batch=rendered[start:start+12]
        sheet=Image.new('RGB',(thumbw*3,thumbh*4),(220,226,232))
        for i,im in enumerate(batch):
            sheet.paste(im.resize((thumbw,thumbh),Image.Resampling.LANCZOS),((i%3)*thumbw,(i//3)*thumbh))
        sheet.save(out_dir/f'contact_sheet_{part}.jpg',quality=92)
    (out_dir/'逐页讲稿.md').write_text('\n'.join(transcript),encoding='utf8')
    with zipfile.ZipFile(ppt) as z:
        names=z.namelist()
        for name in names:
            if name.endswith('.xml') or name.endswith('.rels'):
                ET.fromstring(z.read(name))
        actual=len([n for n in names if re.fullmatch(r'ppt/slides/slide\d+\.xml',n)])
        assert actual==len(SLIDES)
        for name in names:
            if not name.endswith('.rels'): continue
            root=ET.fromstring(z.read(name))
            base=Path(name).parent.parent
            for rel in root:
                if rel.attrib.get('TargetMode')=='External': continue
                import posixpath
                target=posixpath.normpath(str(base/rel.attrib['Target'])) if name!='_rels/.rels' else rel.attrib['Target']
                assert target in names,(name,target)
    verification={'slides':len(SLIDES),'native_editable_text':True,'speaker_notes':True,
                  'xml_parse':'pass','package_relationships':'pass','text_bounds':'pass',
                  'pdf':'same-layout raster preview, not independent Office export',
                  'office_application_rendered':False,
                  'slide_titles':[s.title for s in SLIDES]}
    (out_dir/'presentation_verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2),encoding='utf8')
    return verification
