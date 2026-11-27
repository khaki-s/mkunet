"""Small native-text OOXML presentation writer; standard-library only.

Charts/formulas are embedded PNGs; ordinary text remains editable. Notes and
local source references are included in each slide's speaker notes.
"""
from pathlib import Path
from xml.sax.saxutils import escape
import zipfile
import datetime

EMU=914400
NS='xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
REL='http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
ROOT_TREE='<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'


def xfrm(x,y,w,h):
    return f'<a:xfrm><a:off x="{round(x*EMU)}" y="{round(y*EMU)}"/><a:ext cx="{round(w*EMU)}" cy="{round(h*EMU)}"/></a:xfrm>'


def paras(txt,size=20,color='233346',bold=False,font='Microsoft YaHei'):
    out=[]
    for line in txt.split('\n'):
        rp=f'lang="zh-CN" sz="{round(size*100)}" b="{int(bold)}"'
        out.append(f'<a:p><a:pPr algn="l"><a:lnSpc><a:spcPct val="115000"/></a:lnSpc><a:spcAft><a:spcPts val="0"/></a:spcAft></a:pPr><a:r><a:rPr {rp}><a:solidFill><a:srgbClr val="{color}"/></a:solidFill><a:latin typeface="{font}"/><a:ea typeface="Microsoft YaHei"/><a:cs typeface="Arial"/></a:rPr><a:t xml:space="preserve">{escape(line)}</a:t></a:r><a:endParaRPr lang="zh-CN" sz="{round(size*100)}"/></a:p>')
    return ''.join(out)


def relationship(items):
    return '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'+''.join(f'<Relationship Id="{i}" Type="{REL+t}" Target="{escape(p)}"/>' for i,t,p in items)+'</Relationships>'


class NativeSlide:
    def __init__(self,title,notes=''):
        self.title=title;self.notes=notes;self.nodes=[];self.images=[];self.counter=1

    def next_id(self):
        self.counter+=1;return self.counter

    def text(self,x,y,w,h,text,size=20,color='233346',bold=False,font='Microsoft YaHei'):
        i=self.next_id()
        self.nodes.append(f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="Text {i}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr>{xfrm(x,y,w,h)}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></p:spPr><p:txBody><a:bodyPr wrap="none" lIns="0" tIns="0" rIns="0" bIns="0" anchor="t"><a:noAutofit/></a:bodyPr><a:lstStyle/>{paras(text,size,color,bold,font)}</p:txBody></p:sp>')

    def rect(self,x,y,w,h,fill,line=None):
        i=self.next_id();ln=f'<a:ln w="12700"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln>' if line else '<a:ln><a:noFill/></a:ln>'
        self.nodes.append(f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="Panel {i}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr>{xfrm(x,y,w,h)}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>{ln}</p:spPr></p:sp>')

    def picture(self,x,y,w,h,path):
        i=self.next_id();idx=len(self.images)+1;self.images.append(Path(path))
        self.nodes.append(f'<p:pic><p:nvPicPr><p:cNvPr id="{i}" name="Figure {i}"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="img{idx}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill><p:spPr>{xfrm(x,y,w,h)}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>')

    def xml(self):
        return f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:sld {NS}><p:cSld name="{escape(self.title)}"><p:bg><p:bgPr><a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill><a:effectLst/></p:bgPr></p:bg><p:spTree>{ROOT_TREE}{"".join(self.nodes)}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'


def write_pptx(path,slides,title):
    n=len(slides)
    overrides=[('/ppt/presentation.xml','application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml'),('/ppt/slideMasters/slideMaster1.xml','application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml'),('/ppt/slideLayouts/slideLayout1.xml','application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml'),('/ppt/theme/theme1.xml','application/vnd.openxmlformats-officedocument.theme+xml'),('/ppt/notesMasters/notesMaster1.xml','application/vnd.openxmlformats-officedocument.presentationml.notesMaster+xml'),('/docProps/core.xml','application/vnd.openxmlformats-package.core-properties+xml'),('/docProps/app.xml','application/vnd.openxmlformats-officedocument.extended-properties+xml')]
    for i in range(1,n+1):
        overrides.extend([(f'/ppt/slides/slide{i}.xml','application/vnd.openxmlformats-officedocument.presentationml.slide+xml'),(f'/ppt/notesSlides/notesSlide{i}.xml','application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml')])
    ct='<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>'+''.join(f'<Override PartName="{p}" ContentType="{c}"/>' for p,c in overrides)+'</Types>'
    cmap='<p:clrMap accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" bg1="lt1" bg2="lt2" folHlink="folHlink" hlink="hlink" tx1="dk1" tx2="dk2"/>'
    theme='''<?xml version="1.0" encoding="UTF-8"?><a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="Legacy5"><a:themeElements><a:clrScheme name="Legacy5"><a:dk1><a:srgbClr val="182A3B"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1><a:dk2><a:srgbClr val="556575"/></a:dk2><a:lt2><a:srgbClr val="F4F7FB"/></a:lt2><a:accent1><a:srgbClr val="2463A5"/></a:accent1><a:accent2><a:srgbClr val="BB641E"/></a:accent2><a:accent3><a:srgbClr val="8055A1"/></a:accent3><a:accent4><a:srgbClr val="4E9992"/></a:accent4><a:accent5><a:srgbClr val="88A84F"/></a:accent5><a:accent6><a:srgbClr val="A576B0"/></a:accent6><a:hlink><a:srgbClr val="2463A5"/></a:hlink><a:folHlink><a:srgbClr val="8055A1"/></a:folHlink></a:clrScheme><a:fontScheme name="Chinese"><a:majorFont><a:latin typeface="Microsoft YaHei"/><a:ea typeface="Microsoft YaHei"/><a:cs typeface="Arial"/></a:majorFont><a:minorFont><a:latin typeface="Microsoft YaHei"/><a:ea typeface="Microsoft YaHei"/><a:cs typeface="Arial"/></a:minorFont></a:fontScheme><a:fmtScheme name="Simple"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst><a:lnStyleLst><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:prstDash val="solid"/></a:ln><a:ln w="25400"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:prstDash val="solid"/></a:ln><a:ln w="38100"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:prstDash val="solid"/></a:ln></a:lnStyleLst><a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst><a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst></a:fmtScheme></a:themeElements></a:theme>'''
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml',ct)
        z.writestr('_rels/.rels',relationship([('rId1','officeDocument','ppt/presentation.xml')]).replace('</Relationships>','<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/><Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/></Relationships>'))
        z.writestr('docProps/core.xml',f'<?xml version="1.0"?><cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><dc:title>{escape(title)}</dc:title><dc:creator>Codex</dc:creator><dc:description>BraTS measured ablations, MPSL source audit and interactive demo, 2026-11-04.</dc:description></cp:coreProperties>')
        z.writestr('docProps/app.xml',f'<?xml version="1.0"?><Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes"><Application>PowerPoint</Application><PresentationFormat>On-screen Show (16:9)</PresentationFormat><Slides>{n}</Slides><Notes>{n}</Notes></Properties>')
        ids=''.join(f'<p:sldId id="{255+i}" r:id="slide{i}"/>' for i in range(1,n+1))
        z.writestr('ppt/presentation.xml',f'<?xml version="1.0"?><p:presentation {NS}><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="master"/></p:sldMasterIdLst><p:notesMasterIdLst><p:notesMasterId r:id="notesMaster"/></p:notesMasterIdLst><p:sldIdLst>{ids}</p:sldIdLst><p:sldSz cx="12192000" cy="6858000" type="screen16x9"/><p:notesSz cx="6858000" cy="9144000"/></p:presentation>')
        z.writestr('ppt/_rels/presentation.xml.rels',relationship([('master','slideMaster','slideMasters/slideMaster1.xml'),('notesMaster','notesMaster','notesMasters/notesMaster1.xml')]+[(f'slide{i}','slide',f'slides/slide{i}.xml') for i in range(1,n+1)]))
        z.writestr('ppt/theme/theme1.xml',theme)
        z.writestr('ppt/slideMasters/slideMaster1.xml',f'<?xml version="1.0"?><p:sldMaster {NS}><p:cSld><p:spTree>{ROOT_TREE}</p:spTree></p:cSld>{cmap}<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="layout"/></p:sldLayoutIdLst><p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles></p:sldMaster>')
        z.writestr('ppt/slideMasters/_rels/slideMaster1.xml.rels',relationship([('layout','slideLayout','../slideLayouts/slideLayout1.xml'),('theme','theme','../theme/theme1.xml')]))
        z.writestr('ppt/slideLayouts/slideLayout1.xml',f'<?xml version="1.0"?><p:sldLayout {NS} type="blank" preserve="1"><p:cSld name="Blank"><p:spTree>{ROOT_TREE}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>')
        z.writestr('ppt/slideLayouts/_rels/slideLayout1.xml.rels',relationship([('master','slideMaster','../slideMasters/slideMaster1.xml')]))
        z.writestr('ppt/notesMasters/notesMaster1.xml',f'<?xml version="1.0"?><p:notesMaster {NS}><p:cSld><p:spTree>{ROOT_TREE}</p:spTree></p:cSld>{cmap}<p:notesStyle/></p:notesMaster>')
        z.writestr('ppt/notesMasters/_rels/notesMaster1.xml.rels',relationship([('theme','theme','../theme/theme1.xml')]))
        for i,s in enumerate(slides,1):
            z.writestr(f'ppt/slides/slide{i}.xml',s.xml())
            rels=[('layout','slideLayout','../slideLayouts/slideLayout1.xml'),('notes','notesSlide',f'../notesSlides/notesSlide{i}.xml')]
            for j,img in enumerate(s.images,1):
                target=f'image_s{i}_{j}.png';z.write(img,f'ppt/media/{target}')
                rels.append((f'img{j}','image',f'../media/{target}'))
            z.writestr(f'ppt/slides/_rels/slide{i}.xml.rels',relationship(rels))
            text=paras(s.title+'\n\n'+s.notes,12)
            note=f'<p:sp><p:nvSpPr><p:cNvPr id="2" name="Notes"/><p:cNvSpPr txBox="1"/><p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/>{text}</p:txBody></p:sp>'
            z.writestr(f'ppt/notesSlides/notesSlide{i}.xml',f'<?xml version="1.0"?><p:notes {NS}><p:cSld><p:spTree>{ROOT_TREE}{note}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:notes>')
            z.writestr(f'ppt/notesSlides/_rels/notesSlide{i}.xml.rels',relationship([('master','notesMaster','../notesMasters/notesMaster1.xml'),('slide','slide',f'../slides/slide{i}.xml')]))
