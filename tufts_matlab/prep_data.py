"""Turn the raw Tufts CSVs into the small numeric inputs used by tufts_assign.m."""
import pandas as pd, re, sys
SRC = sys.argv[1] if len(sys.argv) > 1 else '.'
rd = lambda f: pd.read_csv(f'{SRC}/{f}')
B = rd('buildings.csv'); bidx = {i: k+1 for k, i in enumerate(B.id)}
T = pd.read_csv(f'{SRC}/tufts_clean_time_matrix_s.csv', index_col=0)
assert list(T.index) == list(B.name)
pd.DataFrame(T.values).to_csv('walk_s.csv', index=False, header=False)
KEY = [('Joyce Cummings','m011'),('Olin Language','m086'),('Eaton Hall','m010'),('Anderson Wing','m205'),
 ('Robinson Wing','m205'),('Research Lab Wing','m205'),('574 Boston','m131'),('Pearson Hall','m009'),
 ('Barnum Dana','m004'),('Braker','m007'),('Bromfield','m002'),('Granoff','m195'),('Tisch Library','m024'),
 ('Aidekman','m019'),('Miner','m017'),('Sci-Tech','m028'),('Lane Hall','m006'),('Jackson Hall','m040'),
 ('Jackson Gym','m040'),('Eliot-Pearson','m012a'),('East Hall','m038'),('Halligan','m026'),
 ('Psychology Building','m021'),('Paige Hall','m027'),('Lincoln-Filene','m015'),('26 Winthrop','m013'),
 ('Cabot Intercultural','m151'),('Packard Hall','m034'),('Mugar','m018'),('Dowling','m023'),('Tisch Sports','m202')]
TIME = re.compile(r'((?:Mo|Tu|We|Th|Fr)(?:, (?:Mo|Tu|We|Th|Fr))*) (\d+:\d\d[AP]M) - (\d+:\d\d[AP]M)')
def segments(text, known):
    """(days, start, end, location) for every meeting; two times listed together share a location."""
    ms = list(TIME.finditer(text)); out, waiting = [], []
    for k, g in enumerate(ms):
        tail = text[g.end(): ms[k+1].start() if k+1 < len(ms) else len(text)]
        loc = tail.split('Medford/Somerville')[0].strip()
        waiting.append(g.groups())
        if loc:
            if 'Medford/Somerville' not in tail:   # instructor names run on: cut back to a known room
                loc = max((r for r in known if loc.startswith(r)), key=len, default='')
            if loc: out += [w + (loc,) for w in waiting]
            waiting = []
    return out
def mins(t):
    h, m = map(int, t[:-2].split(':')); return (h % 12 + 12*(t[-2:] == 'PM'))*60 + m
D = rd('tufts_classes_fall_2026_full_3384_sections.csv')
D = D[~D['Instruction Mode'].isin(['Online', 'Advisor Consultation'])].copy()
# some departments came through without enrollment figures: estimate them with the median for that section type
D['imputed'] = D['Enrolled'].isna()
kind = D['Section'].str[-3:]
D['Enrolled'] = D['Enrolled'].fillna(D.groupby(kind)['Enrolled'].transform('median')).fillna(0)
texts = D['Days / Times / Location'].dropna().astype(str)
known = {g.group(1).strip() for t in texts for g in re.finditer(r'[AP]M ((?:(?![AP]M ).)+?) Medford/Somerville', t)}
rows = []
for idx, text in texts.items():
    for days, s, e, loc in segments(text, known):
        b = next((i for k, i in KEY if k in loc), None)
        if b is None: continue
        room = re.sub(r'\b(Room|Rm|RM)\.? ?', '', loc).replace(',', ' ')
        room = ' '.join(room.split()).replace('Jackson Gym', 'Jackson Hall')
        cap, enr = D.at[idx, 'Enrollment Capacity'], D.at[idx, 'Enrolled']
        cap = 0 if pd.isna(cap) or cap > 500 else int(cap)      # 999 = "no limit", not a room size
        rows.append(dict(course=D.at[idx, 'Course Code'], sec=D.at[idx, 'Section'], room=room, b=bidx[b],
            days=''.join('1' if d in days.split(', ') else '0' for d in ['Mo','Tu','We','Th','Fr']),
            start=mins(s), end=mins(e), enr=0 if pd.isna(enr) else int(enr), cap=cap, imputed=int(D.at[idx, 'imputed'])))
X = pd.DataFrame(rows)
real = X[X.imputed == 0].groupby('room')[['cap','enr']].max().max(axis=1)
lim = X.room.map(real)
X.loc[(X.imputed == 1) & lim.notna(), 'enr'] = X.enr.where(X.enr <= lim, lim)
rooms = X.groupby('room').agg(b=('b','first'), cap=('cap','max'), enr=('enr','max')).reset_index()
rooms['capacity'] = rooms[['cap','enr']].max(axis=1)
rooms.insert(0, 'room_id', range(1, len(rooms)+1))
rid = dict(zip(rooms.room, rooms.room_id))
X['room_id'] = X.room.map(rid)
X['type'] = X.sec.str[-3:]
# cross-listed rows share room and time: one physical meeting
key = ['room_id','days','start','end']
X['meet_id'] = X.groupby(key, sort=True).ngroup() + 1
M = X.groupby('meet_id').agg(room_id=('room_id','first'), days=('days','first'), start=('start','first'),
    end=('end','first'), size=('enr','max'), movable=('type', lambda t: int(t.isin(['LEC','SEM','RCT']).all()))).reset_index()
M.loc[M['size'] == 0, 'movable'] = 0
# meetings already double-booked in the source data stay where they are
for _, g in M.groupby('room_id'):
    v = g.to_dict('records')
    for i, a in enumerate(v):
        for c in v[i+1:]:
            if a['start'] < c['end'] and c['start'] < a['end'] and any(x == y == '1' for x, y in zip(a['days'], c['days'])):
                M.loc[M.meet_id.isin([a['meet_id'], c['meet_id']]), 'movable'] = 0
general = set(M[M.movable == 1].room_id)
rooms['general'] = rooms.room_id.isin(general).astype(int)
for i, d in enumerate(['mo','tu','we','th','fr']): M[d] = M.days.str[i].astype(int)
rooms[['room_id','b','capacity','general','room']].to_csv('rooms.csv', index=False)
M[['meet_id','room_id','size','movable','start','end','mo','tu','we','th','fr']].rename(columns={'size':'class_size','start':'start_min','end':'end_min'}).to_csv('meetings.csv', index=False)
# primary sections a student can enroll in (a section may meet more than once)
P = X[X.type.isin(['LEC','SEM','STU']) & (X.enr > 0)]
P = P[['course','sec','meet_id','enr']].drop_duplicates()
# a section listed in two rooms at one time: a student attends only one of them
info = M.set_index('meet_id')
def clash(a, b):
    a, b = info.loc[a], info.loc[b]
    return a.start < b.end and b.start < a.end and any(x == y == '1' for x, y in zip(a.days, b.days))
keep = []
for _, g in P.groupby(['course','sec'], sort=False):
    got = []
    for i, m in zip(g.index, g.meet_id):
        if not any(clash(m, o) for o in got): got.append(m); keep.append(i)
P = P.loc[keep].copy()
P['section_id'] = P.groupby(['course','sec']).ngroup() + 1
P['course_id'] = P.groupby('course').ngroup() + 1
P[['section_id','course_id','meet_id','enr']].to_csv('section_meetings.csv', index=False)
cid = dict(zip(P.course, P.course_id))
# degrees by major -> requirement-file major groups
MAP = {'Psychology & brain science':['Psychology','Psychology/Clinical','Biopsychology','Cognitive and Brain Science Studies'],
 'Computer science & data':['Computer Science*','Computer Science (BSCS)*','Data Science'],
 'Biology & biochemistry':['Biology','Biochemistry'],'Politics & international affairs':['International Relations','Political Science'],
 'Economics':['Economics','Quantitative Economics'],'Visual arts & architecture':['Studio Art','Architectural Studies','History of Art and Architecture'],
 'Health, child development & education':['Community Health','Child Study and Human Development','Education**'],
 'Literature, film & media':['English','Film and Media Studies'],'Mechanical & general engineering':['Mechanical Engineering'],
 'Biomedical & chemical engineering':['Biomedical Engineering','Chemical Engineering'],
 'Environmental & earth science':['Applied Environmental Studies','Environmental Studies'],'Human factors':['Engineering Psychology','Human Factors Engineering'],
 'Society & culture':['Sociology','Anthropology'],'Mathematics':['Mathematics','Applied Mathematics'],'History':['History'],
 'Physics':['Physics','Astrophysics'],'Civil & environmental engineering':['Civil Engineering','Environmental Engineering'],
 'Philosophy & religion':['Philosophy','Religion'],'Electrical & computer engineering':['Electrical Engineering','Computer Engineering'],
 'Chemistry':['Chemistry','ACS Certified Chemistry'],'Performing arts':['Music, Sound, and Culture','Theatre and Performance Studies (new in 2021/22)']}
deg = rd('tufts_bachelors_degrees_by_major_2024_25.csv')
U = rd('tufts_requirement_course_universe.csv')
U = U[U.category.str.startswith('Major') & U.course_code.isin(cid)]
maj, elig, k = [], [], 0
for g, names in MAP.items():
    n = deg[deg.Major.isin(names)]['2024/25'].sum()
    cs = sorted({cid[c] for c in U[U.major_group == g].course_code})
    if len(cs) < 4: print('skipped (under 4 offered major courses):', g, len(cs)); continue
    k += 1; maj.append((k, n, g, len(cs))); elig += [(k, c) for c in cs]
pd.DataFrame(maj, columns=['major_id','weight','name','courses']).to_csv('majors.csv', index=False)
pd.DataFrame(elig, columns=['major_id','course_id']).to_csv('eligible.csv', index=False)
print(len(rooms), 'rooms,', rooms.general.sum(), 'general;', len(M), 'meetings,', M.movable.sum(), 'movable;', len(maj), 'major groups')
print(pd.DataFrame(maj).to_string(index=False))
lab = X.groupby('meet_id').apply(lambda g: ' / '.join(sorted(set(g.course + ' ' + g.sec))), include_groups=False)
pd.DataFrame({'meet_id': lab.index, 'classes': lab.values, 'estimated_size': X.groupby('meet_id').imputed.max().values}).to_csv('meeting_labels.csv', index=False)
