"""Draw exact recorded joint-trajectory Dice tables for the two pilot cases."""
from pathlib import Path
from decimal import Decimal
import csv
import json

from PIL import Image, ImageDraw, ImageFont

HERE=Path(__file__).resolve().parent
EXP=HERE.parents[1]/'interactive_val80_protocol_20261105'
OUT=HERE/'interactive_update_20261106/example_visualization_20261106'
OUT.mkdir(parents=True,exist_ok=True)
CASES=('BraTS2021_00020','BraTS2021_00022')
MODES=(('point','点提示','pilot2_points'),('box','框提示','pilot2_boxes'),
       ('point_box','点框联合','pilot2_point_box'))
REGIONS=('WT','TC','ET','ED','NCR')
NAVY='#142B44';TEAL='#007D85';ORANGE='#BD6234';GREY='#5A6D80'
LATIN='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
MONO='/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'
CJK='/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
fonts={}


def font(size,ch='A',mono=False):
    path=MONO if mono else CJK if ord(ch)>=0x2E80 else LATIN
    key=(path,size)
    if key not in fonts:fonts[key]=ImageFont.truetype(path,size)
    return fonts[key]


def text(draw,xy,s,size,fill=NAVY,center=False,mono=False):
    x,y=xy
    if center:x-=sum(font(size,c,mono).getlength(c) for c in s)/2
    for c in s:
        f=font(size,c,mono)
        draw.text((round(x),round(y+size*.90)),c,font=f,fill=fill,anchor='ls')
        x+=f.getlength(c)


all_rows=[]
case_rows={}
source_files=[]
for case in CASES:
    rows=[];baseline=None
    for kind,label,folder in MODES:
        path=EXP/'runs/local_v2_pointbox'/folder/'records/joint'/f'{case}.json'
        r=json.loads(path.read_text(),parse_float=Decimal)
        assert r['status']=='complete' and r['target']=='joint'
        source_files.append(str(path))
        b0=[r['budgets']['0']['metrics'][region]['dice'] for region in REGIONS]
        if baseline is None:baseline=b0
        else:assert baseline==b0
        for budget in (0,1,3,5):
            b=r['budgets'][str(budget)]
            assert b['actual_rounds']==budget
            assert b['actual_points']==(budget if kind in ('point','point_box') else 0)
            assert b['actual_boxes']==(budget if kind in ('box','point_box') else 0)
            row={'case_id':case,'kind':kind,'mode':label,'round':budget,
                 'actual_points':b['actual_points'],'actual_boxes':b['actual_boxes']}
            for region in REGIONS:
                m=b['metrics'][region]
                expected=2*m['tp']/(2*m['tp']+m['fp']+m['fn'])
                assert abs(float(m['dice'])-expected)<1e-15
                row[region]=str(m['dice'])
            rows.append(row);all_rows.append(row)
    case_rows[case]=rows


def render(case,percent=False):
    width,height=3200,1510
    im=Image.new('RGB',(width,height),'white');draw=ImageDraw.Draw(im)
    draw.rectangle((0,0,width,13),fill=TEAL)
    text(draw,(90,45),case+'  |  0 / 1 / 3 / 5 轮 Dice',53)
    heading=('Dice %：保留6位小数' if percent else 'Dice (0–1)：直接显示记录中的原始数值，不截断小数')
    text(draw,(90,123),'joint 共享交互预算  ·  三维全体积指标  ·  '+heading,31,fill=GREY)
    widths=[260,130,280,470,470,470,470,470]
    edges=[90]
    for w in widths:edges.append(edges[-1]+w)
    top,header_h,row_h=202,88,82
    draw.rectangle((edges[0],top,edges[-1],top+header_h),fill=NAVY)
    headers=['模式','轮次','累计点 / 框',*REGIONS]
    for i,label in enumerate(headers):
        text(draw,((edges[i]+edges[i+1])/2,top+26),label,34,fill='white',center=True)
    rows=case_rows[case]
    for i,row in enumerate(rows):
        y=top+header_h+i*row_h
        bg='#F2F6F9' if row['round']==0 else '#FFFFFF' if i%2 else '#F8FAFC'
        draw.rectangle((edges[1],y,edges[-1],y+row_h),fill=bg)
        if i%4==0:
            draw.rectangle((edges[0],y,edges[1],y+4*row_h),fill='#E8F2F3')
            text(draw,((edges[0]+edges[1])/2,y+4*row_h/2-35),row['mode'],37,fill=TEAL,center=True)
            text(draw,((edges[0]+edges[1])/2,y+4*row_h/2+17),row['kind'],23,fill=GREY,center=True)
        text(draw,((edges[1]+edges[2])/2,y+25),str(row['round']),35,center=True)
        counts=f"{row['actual_points']} 点 / {row['actual_boxes']} 框"
        text(draw,((edges[2]+edges[3])/2,y+26),counts,31,center=True)
        for j,region in enumerate(REGIONS,3):
            value=Decimal(row[region]);base=Decimal(rows[0][region])
            colour=GREY if value==base else TEAL if value>base else ORANGE
            display=f'{value*100:.6f}' if percent else row[region]
            text(draw,((edges[j]+edges[j+1])/2,y+27),display,32,fill=colour,center=True,mono=True)
        draw.line((edges[1],y+row_h,edges[-1],y+row_h),fill='#DBE4EB',width=1)
        if i%4==3:draw.line((edges[0],y+row_h,edges[-1],y+row_h),fill='#8EA6B4',width=3)
    bottom=top+header_h+12*row_h
    text(draw,(90,bottom+29),'颜色相对初始 M0：青色 = 提高；橙色 = 降低；灰色 = 不变。',30,fill=GREY)
    text(draw,(90,bottom+83),'点框联合第 n 轮 = 累计 n 点 + n 框；三组独立从相同 M0 开始。',30,fill=GREY)
    text(draw,(90,bottom+137),'来源：runs/local_v2_pointbox/pilot2_{points,boxes,point_box}/records/joint/',25,fill=GREY)
    name=case[-5:]+'_dice_0_1_3_5'+('_percent' if percent else '')
    im.save(OUT/(name+'.png'),dpi=(200,200))
    im.save(OUT/(name+'.pdf'),resolution=200)
    return name+'.png'


images=[]
for case in CASES:
    images.extend((render(case),render(case,True)))
csv_path=OUT/'two_cases_dice_0_1_3_5_full_precision.csv'
with csv_path.open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(all_rows[0]));writer.writeheader();writer.writerows(all_rows)
result={'scope':'joint, two-case pilot','images':images,'rows':all_rows,
        'source_record_files':source_files,'precision':'source decimal strings preserved without rounding',
        'percent_image_precision':'6 decimal places',
        'verified_metric_values':len(all_rows)*len(REGIONS),
        'validation':'all Dice values checked against recorded TP / FP / FN; same M0 across modes',
        'new_inference':False}
(OUT/'two_cases_dice_0_1_3_5_full_precision.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(json.dumps({k:v for k,v in result.items() if k not in ('rows','source_record_files')},ensure_ascii=False,indent=2))
