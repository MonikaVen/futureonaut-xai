"""Build the printable handbook from the same manifest as the browser lab."""
from pathlib import Path
import json, sys
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, KeepTogether
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
ROOT=Path(__file__).resolve().parents[1]
M=json.loads((ROOT/'futureonaut_xai/web/academy_manifest.json').read_text())
fonts=Path('/usr/share/fonts/truetype/dejavu')
pdfmetrics.registerFont(TTFont('DVS',str(fonts/'DejaVuSans.ttf')))
pdfmetrics.registerFont(TTFont('DVS-B',str(fonts/'DejaVuSans-Bold.ttf')))
pdfmetrics.registerFontFamily('DVS',normal='DVS',bold='DVS-B',italic='DVS',boldItalic='DVS-B')
NAVY=colors.HexColor('#132D43');TEAL=colors.HexColor('#087D7A');MUTED=colors.HexColor('#536A7C');LIGHT=colors.HexColor('#EAF4F4')
styles={
 'eyebrow':ParagraphStyle('eyebrow',fontName='DVS-B',fontSize=9,leading=12,textColor=TEAL,spaceAfter=5),
 'title':ParagraphStyle('title',fontName='DVS-B',fontSize=23,leading=28,textColor=NAVY,spaceAfter=8),
 'subtitle':ParagraphStyle('subtitle',fontName='DVS',fontSize=12,leading=16,textColor=MUTED,spaceAfter=14),
 'h':ParagraphStyle('h',fontName='DVS-B',fontSize=11,leading=14,textColor=NAVY,spaceBefore=10,spaceAfter=5),
 'body':ParagraphStyle('body',fontName='DVS',fontSize=9.6,leading=14,textColor=NAVY,spaceAfter=7),
 'small':ParagraphStyle('small',fontName='DVS',fontSize=8.5,leading=12,textColor=MUTED,spaceAfter=6),
 'ref':ParagraphStyle('ref',fontName='DVS',fontSize=9,leading=13,textColor=NAVY,spaceAfter=8),
 'cell':ParagraphStyle('cell',fontName='DVS',fontSize=8.2,leading=11,textColor=NAVY),
}
P=lambda x,style='body':Paragraph(escape(str(x)),styles[style])
S=[]
def add(x,style='body'): S.append(P(x,style))
def callout(label,x):
    p=Paragraph('<b>'+escape(label)+'</b><br/>'+escape(x),styles['body'])
    t=Table([[p]],colWidths=[174*mm]);t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),LIGHT),('BOX',(0,0),(-1,-1),0.4,colors.HexColor('#C2DEDC')),('LEFTPADDING',(0,0),(-1,-1),10),('RIGHTPADDING',(0,0),(-1,-1),10),('TOPPADDING',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),8)]));S.append(t);S.append(Spacer(1,8))
add('FUTUREONAUT ACADEMY  /  INSTRUCTOR & STUDENT HANDBOOK','eyebrow');add('The Architecture of Intelligence','title');add('Artificial intelligence: from learning to autonomous intelligence','subtitle')
callout('Course design','Undergraduate • 15 weeks • 6 ECTS • 60 contact hours + 100 hours independent study. Each week includes a 2-hour lecture and a 2-hour guided lab. Prerequisites: introductory Python, linear algebra, probability and calculus.')
add('How to use the course','h');add('Open Futureonaut_Academy_v0.6.html in a modern browser. Choose the week, read the objectives, write a hypothesis, run the experiment and step through the computation. Save one run before changing parameters, compare results, and export JSON evidence. Week 7 includes its own neural model builder and export controls. Readings require internet.')
add('Learning cycle','h');add('Observe → Predict → Intervene → Verify → Explain → Generalise. Lecture blocks total 110 minutes; reserve 10 minutes for questions. Labs: 15 minutes hypothesis, 60 minutes guided interventions, 25 minutes independent numerical verification, 20 minutes discussion and evidence export.')
add('Assessment and project','h');add('Labs 30%; midterm 15%; capstone 35%; final 20%. Lab rubric: execution 25%, numerical reconstruction 25%, matched comparison 25%, explanation and limitations 25%. Project milestones: W4 topic, W6 hypothesis, W8 baseline, W10 implementation, W12 results, W14 report, W15 defence. Deliver repository, scripts, 4–6 page report and 10-minute defence.')
add('Reading and implementation conventions','h');add('The laboratories use synthetic, small models and real numerical computations, not scripted results. Reference papers explain broader models than the teaching implementations. Readings include classic research papers and one supplementary standard. Browser evidence is formative, not tamper-proof assessment. The full source archive includes editable Markdown notes and runnable Python extensions.')
S.append(PageBreak())
add('COURSE MAP','eyebrow');add('15 missions','title');data=[[P('Week','cell'),P('Topic','cell'),P('Executable laboratory','cell')]]
labnames=['Rules vs learned classifier','Quadratic gradient descent + clipping','BFS, A*, Horn inference','Least squares + logistic classifier','K-means and rank-one PCA','Polynomial complexity and ridge','Live dynamic neural model builder','Cross-correlation, ReLU, pooling','RNN/BPTT + causal dilated TCN','Multi-head attention, masking, residual','Smoothed bigram sampling','TF-IDF, evidence and abstention','Tabular Q-learning','Learned affine dynamics + MPC','Simulated tool permission audit']
for w,l in zip(M['weeks'],labnames):data.append([P(f"{w['week']:02}",'cell'),P(w['title'],'cell'),P(l,'cell')])
t=Table(data,colWidths=[16*mm,66*mm,92*mm],repeatRows=1);t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#D6ECEB')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F4F7FA')]),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),('LINEBELOW',(0,0),(-1,0),.7,TEAL)]));S.append(t)
add('Independent coding','h');add('Run python curriculum/python_extensions.py from the installed repository to see independent NumPy examples for W6, W8, W9, W10, W11 and W14. Modify these reference examples or write your own code. Compare computations, not necessarily random samples, across runtimes.')
for w in M['weeks']:
    S.append(PageBreak());add(f"WEEK {w['week']:02d} / LECTURE · 120 MIN",'eyebrow');add(w['title'],'title');add(w['mission'],'subtitle');add('Learning objectives','h')
    for o in w['objectives']:add('• '+o)
    for heading,body in w['lecture']:add(heading,'h');add(body)
    callout('Worked example',w['worked_example']);add('Discussion (10 min)','h');add(w['discussion']);add('Implementation scope','h');add(w['scope'],'small')
    S.append(PageBreak());add(f"WEEK {w['week']:02d} / GUIDED LAB · 120 MIN",'eyebrow');add(w['mission'],'title');add('Predict → intervene → inspect → explain','subtitle')
    for i,exercise in enumerate(w['exercise'],1):add(f'Exercise {i:02d}','h');add(exercise)
    callout('Evidence to submit',w['deliverable']);add('Competency checkpoint','h');add(w['checkpoint']);add('Research readings','h')
    for p in w['papers']:
        S.append(Paragraph(f'<link href="{escape(p["url"])}" color="#087D7A"><b>{escape(p["title"])}</b></link><br/>{escape(p["question"])}',styles['ref']))
    add('Reflection','h');add('What did your evidence support? What assumptions, limitations or alternate explanations remain?','small')
    for _ in range(2):
        tt=Table([['']],colWidths=[174*mm],rowHeights=[8*mm]);tt.setStyle(TableStyle([('LINEBELOW',(0,0),(-1,-1),.3,colors.HexColor('#D5DEE7'))]));S.append(tt)
A=json.loads((ROOT/'futureonaut_xai/web/advanced_manifest.json').read_text())
S.append(PageBreak());add('ADVANCED STUDY / 21 LABORATORIES','eyebrow');add('Beyond the core semester','title');add('Optional independent study or a follow-on semester','subtitle')
callout('Execution model','All 21 advanced experiments execute in Python. The embedded catalogue replays real default traces, generates configurable CLI commands and imports new JSON results. Bayes and a noiseless optimiser subset also run live in the browser. Install the advanced extra for PyTorch and scikit-learn experiments.')
add('Installation and execution','h');add('python -m pip install -e ".[advanced]"');add('python -m futureonaut_xai.advanced --list');add('python -m futureonaut_xai.advanced sequence')
add('Independent investigation protocol','h');add('For each laboratory, predict the outcome, run a default configuration, change one setting, inspect the raw numerical evidence, reconstruct at least one operation, compare matched results and explain limitations. Optional advanced work is outside the 60-hour core contact budget.')
add('Evidence and assessment','h');add('Submit default/intervention JSON traces, an explicit calculation, a comparison table and a 150-word reflection. Use the same seed and held-out examples across comparable experiments. The traces establish computational evidence, not student learning effectiveness.')
add('Scope','h');add('Teaching-size synthetic data and models; selected observed states. The SSM is not full Mamba, the latent learner is not complete JEPA/Dreamer, LoRA adapts only a small output head, and retrieval generation is a miniature neural demonstration. No real external agent tools, production privacy claims or validated grading.')
for lab in A['labs']:
    S.append(PageBreak());add(f"WEEK {lab['week']:02d} / ADVANCED LAB · OPTIONAL",'eyebrow');add(lab['title'],'title');add('Lecture and experimental foundations','h');add(lab['lecture']);callout('Implementation scope',lab['scope']);add('Run and configure','h');add('python -m futureonaut_xai.advanced '+lab['id'],'small');add('Parameter choices: '+', '.join(k+' = '+str(v) for k,v in lab['parameters'].items()),'small');add('Guided exercises','h')
    for i,e in enumerate(lab['exercises'],1):add(str(i)+'. '+e)
    add('Evidence to submit','h');add('Default and intervention traces, manual numerical verification, comparative results and a 150-word reflection.','small');add('Research readings','h')
    for p in lab['papers']:S.append(Paragraph(f'<link href="{escape(p["url"])}" color="#087D7A"><b>{escape(p["title"])}</b></link>',styles['ref']))
def page(canvas,doc):
    canvas.setStrokeColor(colors.HexColor('#D5DEE7'));canvas.line(18*mm,16*mm,192*mm,16*mm);canvas.setFont('DVS',8);canvas.setFillColor(MUTED);canvas.drawString(18*mm,11*mm,'FUTUREONAUT XAI  •  v0.6.0  •  December 2026');canvas.drawRightString(192*mm,11*mm,str(doc.page))
out=Path(sys.argv[1] if len(sys.argv)>1 else ROOT/'curriculum'/'Handbook.pdf')
SimpleDocTemplate(str(out),pagesize=A4,leftMargin=18*mm,rightMargin=18*mm,topMargin=17*mm,bottomMargin=21*mm,title='Futureonaut Academy — Lecture and Laboratory Handbook',author='Futureonaut XAI').build(S,onFirstPage=page,onLaterPages=page)
