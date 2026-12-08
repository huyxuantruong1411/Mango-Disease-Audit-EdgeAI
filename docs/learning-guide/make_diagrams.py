from pathlib import Path
from html import escape
ROOT=Path(__file__).parent

PALETTE={'blue':'#2563EB','teal':'#0F766E','violet':'#7C3AED','amber':'#B45309','red':'#B91C1C','green':'#15803D','ink':'#172033','muted':'#64748B','line':'#CBD5E1','bg':'#F8FAFC','lightblue':'#DBEAFE','lightteal':'#CCFBF1','lightviolet':'#EDE9FE','lightamber':'#FEF3C7','lightred':'#FEE2E2','lightgreen':'#DCFCE7'}

def esc(x): return escape(str(x))
def svg_start(title, width=1200, height=700):
    return [f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">
<title>{esc(title)}</title><defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="{PALETTE['muted']}"/></marker><filter id="shadow" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="3" stdDeviation="5" flood-color="#0F172A" flood-opacity=".09"/></filter></defs>
<rect width="100%" height="100%" fill="white"/>
<text x="56" y="58" font-family="Inter,Arial,sans-serif" font-size="30" font-weight="700" fill="{PALETTE['ink']}">{esc(title)}</text>''']
def rect(x,y,w,h,fill,stroke='none',rx=18,shadow=False):
    s=' filter="url(#shadow)"' if shadow else ''
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="2"{s}/>'
def text(x,y,t,size=20,color=None,weight=500,anchor='start'):
    return f'<text x="{x}" y="{y}" font-family="Inter,Arial,sans-serif" font-size="{size}" font-weight="{weight}" fill="{color or PALETTE["ink"]}" text-anchor="{anchor}">{esc(t)}</text>'
def line(x1,y1,x2,y2,color=None,width=3,arrow=False,dash=None):
    attrs=f' stroke="{color or PALETTE["muted"]}" stroke-width="{width}"'
    if arrow: attrs+=' marker-end="url(#arrow)"'
    if dash: attrs+=f' stroke-dasharray="{dash}"'
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"{attrs}/>'
def write(lang,name,parts):
    d=ROOT/'assets'/lang; d.mkdir(parents=True,exist_ok=True)
    (d/name).write_text('\n'.join(parts+['</svg>']),encoding='utf-8')

labels={
'vi':{
'arch':'Luồng xử lý một ảnh lá xoài','input':'Ảnh đầu vào','prep':'Chuẩn hóa + xử lý chất lượng','feat':'Trích xuất 7 nhánh đặc trưng','raw':'Vector 2.003 chiều','pca':'Block-PCA: 2.003 → 303','stage1':'Stage 1: Logistic Regression','gate':'Confidence ≥ ngưỡng?','fast':'Đủ tin cậy: chấp nhận','stage2':'Chưa đủ: Stage 2 ensemble','out':'Nhãn bệnh + confidence',
'audit':'Vì sao cần chia theo specimen?','random':'Random split theo file ảnh','train':'TRAIN','test':'TEST','same':'CÙNG MỘT LÁ','risk':'Rủi ro: ảnh cùng lá rơi vào cả Train và Test','group':'Group split theo cụm ảnh','safe':'Mỗi cụm chỉ nằm trong một tập','ok':'ĐÁNH GIÁ ĐÁNG TIN HƠN',
'quality':'Ba cổng kiểm tra chất lượng ảnh','noise':'1. Nhiễu (Noise)','noiseq':'Đo MAD trên residual','noisea':'Chỉ blur khi vượt ngưỡng','glare':'2. Lóa (Glare)','glareq':'V cao + S thấp','glarea':'Làm mượt cục bộ vùng lóa','contrast':'3. Tương phản','contrastq':'Đo độ phân tán kênh L*','contrasta':'Kéo giãn + CLAHE nhẹ khi cần',
'feature':'Bảy nhánh đặc trưng → 2.003 chiều','d':'Số chiều','total':'TỔNG: 2.003D','other':'Sáu nhánh non-HOG = 239D','hog':'HOG là khối lớn nhất: 1.764D',
'gateTitle':'Cổng confidence và hai tầng phân loại','x':'Vector đầu vào 303D','p1':'Stage 1: Logistic Regression','conf':'Lấy xác suất lớn nhất','yes':'≥ 0.65','no':'< 0.65','accept':'Chấp nhận Stage 1','ensemble':'Stage 2: SVM + MLP + kNN','blend':'P cuối = 0.30 P1 + 0.70 P2','result':'Kết quả cuối',
'domain':'Khoảng cách giữa in-domain và MLDID','source':'Nguồn: MangoLeafBD','zero':'MLDID zero-shot','canon':'MLDID canonical pose','coral':'MLDID + CORAL','acc':'Accuracy (%)','warn':'Canonical pose cải thiện, nhưng external generalization vẫn thấp.'},
'en':{
'arch':'One-image processing pipeline','input':'Input image','prep':'Standardization + quality processing','feat':'Extract seven feature branches','raw':'2,003-dimensional vector','pca':'Block-PCA: 2,003 → 303','stage1':'Stage 1: Logistic Regression','gate':'Confidence ≥ threshold?','fast':'Confident: accept','stage2':'Uncertain: Stage 2 ensemble','out':'Disease label + confidence',
'audit':'Why split by specimen?','random':'Random split by image file','train':'TRAIN','test':'TEST','same':'SAME LEAF','risk':'Risk: images of one leaf appear in Train and Test','group':'Group split by image cluster','safe':'Each cluster belongs to one split only','ok':'MORE TRUSTWORTHY EVALUATION',
'quality':'Three image-quality gates','noise':'1. Noise','noiseq':'Estimate MAD on residual','noisea':'Blur only when threshold is crossed','glare':'2. Glare','glareq':'High V + low S','glarea':'Locally smooth the glare region','contrast':'3. Contrast','contrastq':'Measure spread of LAB L*','contrasta':'Stretch + mild CLAHE when needed',
'feature':'Seven feature branches → 2,003 dimensions','d':'Dimensions','total':'TOTAL: 2,003D','other':'Six non-HOG branches = 239D','hog':'HOG is the largest block: 1,764D',
'gateTitle':'Confidence gate and two-stage classification','x':'303D input vector','p1':'Stage 1: Logistic Regression','conf':'Take maximum class probability','yes':'≥ 0.65','no':'< 0.65','accept':'Accept Stage 1','ensemble':'Stage 2: SVM + MLP + kNN','blend':'Final P = 0.30 P1 + 0.70 P2','result':'Final result',
'domain':'In-domain versus MLDID performance','source':'Source: MangoLeafBD','zero':'MLDID zero-shot','canon':'MLDID canonical pose','coral':'MLDID + CORAL','acc':'Accuracy (%)','warn':'Canonical pose improves the result, but external generalization remains weak.'}}

for lang,L in labels.items():
    # Architecture
    p=svg_start(L['arch'],1200,850)
    boxes=[(430,95,340,65,'lightblue','blue',L['input']),(430,200,340,65,'lightteal','teal',L['prep']),(430,305,340,65,'lightviolet','violet',L['feat']),(430,410,340,65,'lightamber','amber',L['raw']),(430,515,340,65,'lightblue','blue',L['pca']),(430,620,340,65,'lightgreen','green',L['stage1']),(430,725,340,65,'lightviolet','violet',L['out'])]
    for x,y,w,h,fill,stroke,t in boxes:
        p.append(rect(x,y,w,h,PALETTE[fill],PALETTE[stroke],16,True)); p.append(text(x+w/2,y+40,t,21,PALETTE['ink'],650,'middle'))
    for y1,y2 in [(160,200),(265,305),(370,410),(475,515),(580,620),(685,725)]: p.append(line(600,y1,600,y2,arrow=True))
    write(lang,'01_architecture.svg',p)

    # Audit split diagram
    p=svg_start(L['audit'],1200,610)
    # left random panel
    p.append(rect(50,95,510,420,'#FFF7F7','#FCA5A5',22,True)); p.append(text(305,135,L['random'],24,PALETTE['red'],700,'middle'))
    # cluster circles / cards
    colors=['#2563EB','#2563EB','#2563EB','#16A34A']
    coords=[(135,230),(260,230),(385,230),(260,360)]
    for i,(x,y) in enumerate(coords):
        p.append(rect(x,y,90,64,colors[i], 'none',14)); p.append(text(x+45,y+39,f'Leaf X · {i+1}',15,'white',650,'middle'))
    p.append(rect(100,175,200,38,'#DBEAFE','none',9)); p.append(text(200,200,L['train'],16,PALETTE['blue'],700,'middle'))
    p.append(rect(325,175,180,38,'#DCFCE7','none',9)); p.append(text(415,200,L['test'],16,PALETTE['green'],700,'middle'))
    p.append(text(305,465,L['risk'],17,PALETTE['red'],600,'middle'))
    # right group panel
    p.append(rect(635,95,515,420,'#F0FDF4','#86EFAC',22,True)); p.append(text(892,135,L['group'],24,PALETTE['green'],700,'middle'))
    for x,y,col,label in [(710,230,'#2563EB','Cluster A'),(900,230,'#16A34A','Cluster B')]:
        p.append(rect(x,y,150,130,'#FFFFFF','#CBD5E1',18));
        for j in range(3):
            p.append(rect(x+15+j*40,y+22,32,42,col,'none',7))
        p.append(text(x+75,y+100,label,18,PALETTE['ink'],650,'middle'))
    p.append(text(892,420,L['safe'],18,PALETTE['green'],650,'middle'))
    p.append(rect(710,455,365,42,'#DCFCE7','none',12)); p.append(text(892,483,L['ok'],18,PALETTE['green'],750,'middle'))
    write(lang,'02_audit_split.svg',p)

    # Quality gates
    p=svg_start(L['quality'],1200,540)
    cards=[(55,'noise','noiseq','noisea','lightblue','blue'),(430,'glare','glareq','glarea','lightamber','amber'),(805,'contrast','contrastq','contrasta','lightteal','teal')]
    for x,title,desc,action,fill,stroke in cards:
        p.append(rect(x,130,340,330,PALETTE[fill],PALETTE[stroke],24,True))
        p.append(text(x+170,195,L[title],24,PALETTE[stroke],750,'middle'))
        p.append(line(x+50,220,x+290,220,PALETTE[stroke],2))
        p.append(text(x+170,285,L[desc],19,PALETTE['ink'],550,'middle'))
        p.append(rect(x+30,335,280,82,'white','none',14))
        p.append(text(x+170,382,L[action],18,PALETTE[stroke],650,'middle'))
    write(lang,'03_quality_gates.svg',p)

    # Feature map bars, normalizing display lengths to max 1764
    p=svg_start(L['feature'],1250,700)
    branches=[('HSV',52,'#0F766E'),('LAB',57,'#2563EB'),('LBP',28,'#7C3AED'),('5-Patch',45,'#B45309'),('Quality q',7,'#64748B'),('MGCT',50,'#BE123C'),('HOG',1764,'#4338CA')]
    x0=230; maxw=700
    for i,(name,val,col) in enumerate(branches):
        y=140+i*65
        p.append(text(75,y+26,name,21,PALETTE['ink'],650))
        p.append(rect(x0,y,max(10,maxw*val/1764),34,col,'none',8))
        p.append(text(x0+max(10,maxw*val/1764)+18,y+25,f'{val:,}D',20,PALETTE['ink'],650))
    p.append(rect(70,610,530,54,'#DBEAFE','none',12)); p.append(text(335,645,L['other'],19,PALETTE['blue'],700,'middle'))
    p.append(rect(640,610,520,54,'#EDE9FE','none',12)); p.append(text(900,645,L['total'],19,PALETTE['violet'],700,'middle'))
    write(lang,'04_feature_dimensions.svg',p)

    # Two stage gate
    p=svg_start(L['gateTitle'],1200,700)
    p.append(rect(430,95,340,70,'#DBEAFE','#2563EB',18,True)); p.append(text(600,138,L['x'],23,PALETTE['blue'],700,'middle'))
    p.append(line(600,165,600,205,arrow=True))
    p.append(rect(400,205,400,70,'#CCFBF1','#0F766E',18,True)); p.append(text(600,248,L['p1'],23,PALETTE['teal'],700,'middle'))
    p.append(line(600,275,600,310,arrow=True)); p.append(text(600,345,L['conf'],19,PALETTE['ink'],650,'middle'))
    p.append(line(600,355,600,390,arrow=True)); p.append(rect(445,390,310,62,'#FEF3C7','#B45309',16,True)); p.append(text(600,429,L['gate'],21,PALETTE['amber'],700,'middle'))
    # branches
    p.append(line(500,452,300,505,PALETTE['green'],3,True)); p.append(line(700,452,900,505,PALETTE['red'],3,True))
    p.append(rect(90,505,420,72,'#DCFCE7','#15803D',16,True)); p.append(text(300,535,L['yes'],19,PALETTE['green'],700,'middle')); p.append(text(300,558,L['accept'],18,PALETTE['green'],650,'middle'))
    p.append(rect(690,505,420,72,'#FEE2E2','#B91C1C',16,True)); p.append(text(900,535,L['no'],19,PALETTE['red'],700,'middle')); p.append(text(900,558,L['ensemble'],18,PALETTE['red'],650,'middle'))
    p.append(line(900,577,900,610,arrow=True)); p.append(text(900,638,L['blend'],17,PALETTE['ink'],600,'middle'))
    p.append(line(300,577,300,665,PALETTE['green'],2,True)); p.append(line(900,650,900,665,PALETTE['muted'],2,True));
    p.append(rect(385,645,430,45,'#EDE9FE','#7C3AED',12)); p.append(text(600,674,L['result'],20,PALETTE['violet'],750,'middle'))
    write(lang,'05_two_stage_gate.svg',p)

    # Domain shift bar chart
    p=svg_start(L['domain'],1200,610)
    p.append(text(65,115,L['acc'],17,PALETTE['muted'],650))
    left=270; base=480; chartw=780; chartH=320
    p.append(line(left,base,left+chartw,base,PALETTE['muted'],2))
    for v in [0,20,40,60,80,100]:
        y=base-chartH*v/100
        p.append(line(left,y,left+chartw,y,'#E2E8F0',1))
        p.append(text(left-20,y+6,str(v),15,PALETTE['muted'],500,'end'))
    vals=[99.34,31.27,42.63,31.43]
    names=[L['source'],L['zero'],L['canon'],L['coral']]
    cols=['#15803D','#B91C1C','#2563EB','#B45309']
    slot=chartw/4
    for i,(v,n,c) in enumerate(zip(vals,names,cols)):
        x=left+i*slot+35; h=chartH*v/100
        p.append(rect(x,base-h,105,h,c,'none',10))
        p.append(text(x+52,base-h-12,f'{v:.2f}%',18,c,700,'middle'))
        p.append(text(x+52,base+32,n,16,PALETTE['ink'],600,'middle'))
    p.append(text(600,570,L['warn'],18,PALETTE['red'],650,'middle'))
    write(lang,'06_domain_shift.svg',p)
