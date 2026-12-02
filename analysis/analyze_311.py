"""Analysis for 'Do Bostonians Know About 311 - and Use It?'
Usage: python3 analyze_311.py <311_2024.csv> <survey_export.csv> <out_dir>
"""
import sys, json, pandas as pd, numpy as np
src, survey_path, out = sys.argv[1:4]
df = pd.read_csv(src, dtype=str)
raw_n = len(df)

# ---- Channel coding ----
CH = {'Citizens Connect App':'App (BOS:311)','Constituent Call':'Phone call','Self Service':'Website',
      'Employee Generated':'City employee','City Worker App':'City employee'}
df['channel'] = df.source.map(CH)
df['resident'] = df.source.isin(['Citizens Connect App','Constituent Call','Self Service'])

# ---- Request-type groups matching survey Q8 ----
def group(r):
    t, reason = str(r['type']), str(r['reason'])
    if 'Graffiti' in t or reason == 'Graffiti': return 'Graffiti'
    if reason in ('Highway Maintenance','Pothole','Sidewalk Cover / Manhole','Bridge Maintenance'): return 'Potholes or street repair'
    if reason in ('Street Cleaning','Sanitation','Recycling'): return 'Trash or street cleaning'
    if reason in ('Enforcement & Abandoned Vehicles','Noise Disturbance','Generic Noise Disturbance','Parking Complaints','Office of The Parking Clerk'): return 'Noise or parking'
    return 'Other'
df['group'] = df.apply(group, axis=1)

# ---- Neighborhood standardization ----
NB = {'South Boston / South Boston Waterfront':'South Boston','Brighton':'Allston / Brighton','Allston':'Allston / Brighton',
      'Mattapan':'Greater Mattapan','Fenway / Kenmore / Audubon Circle / Longwood':'Fenway / Kenmore'}
df['nb'] = df.neighborhood.replace(NB)
nb_ok = df.nb.notna() & ~df.nb.isin(['Boston','Chestnut Hill'])

citywide_res = df.resident.mean()
nbt = df[nb_ok].groupby('nb').agg(total=('resident','size'), resident=('resident','sum'))
nbt['share'] = nbt.resident / nbt.total
nbt['pp_diff'] = (nbt.share - citywide_res) * 100
nbt = nbt.sort_values('share', ascending=False)
STUDENT = ['Fenway / Kenmore','Mission Hill','Allston / Brighton','Roxbury','South End']
nbt['student'] = nbt.index.isin(STUDENT)

# ---- ZIP level for map ----
z = df.location_zipcode.fillna('').str.extract(r'(\d{5})')[0]
lat = pd.to_numeric(df.latitude, errors='coerce'); lon = pd.to_numeric(df.longitude, errors='coerce')
default_pt = (lat.round(4) == 42.3594) & (lon.round(4) == -71.0587)   # city's default geocode
df['zip'] = z
zip_ok = z.str.startswith('021', na=False)
zd = df[zip_ok].copy(); zd['lat'] = lat[zip_ok]; zd['lon'] = lon[zip_ok]
cent = zd[~default_pt[zip_ok] & zd.lat.between(42.2, 42.45)].groupby('zip')[['lat','lon']].median()
zip_counts = zd.groupby('zip').size()
keep = zip_counts[zip_counts >= 500].index.intersection(cent.index)
zip_nb = zd[zd.nb.notna() & ~zd.nb.isin(['Boston'])].groupby('zip').nb.agg(lambda s: s.value_counts().index[0])
GROUPS = ['All requests','Trash or street cleaning','Noise or parking','Potholes or street repair','Graffiti','Other']
zips = []
for zc in keep:
    sub = zd[zd.zip == zc]
    rec = {'zip': zc, 'nb': zip_nb.get(zc, ''), 'lat': round(cent.loc[zc,'lat'],5), 'lon': round(cent.loc[zc,'lon'],5), 'all':{}, 'res':{}}
    for g in GROUPS:
        s = sub if g == 'All requests' else sub[sub.group == g]
        rec['all'][g] = int(len(s)); rec['res'][g] = int(s.resident.sum())
    zips.append(rec)

# ---- Channel + type mix ----
ch_all = df.channel.value_counts()
ch_res = df[df.resident].channel.value_counts(normalize=True)
type_res = df[df.resident].group.value_counts(normalize=True)
type_res_n = df[df.resident].group.value_counts()

# ---- Survey ----
s = pd.read_csv(survey_path, skiprows=[1,2])
s = s[s.Finished.astype(str) == 'True']
cols = {'Q2':'neighborhood','Q3':'tenure','Q4':'heard','Q5':'purpose','Q6':'knew_app','Q7':'used','Q8':'channel',
        'Q9':'used_for','Q10':'barrier','Q11':'experience','Q12':'likely'}
s = s.rename(columns=cols)[list(cols.values())].reset_index(drop=True)
s.insert(0, 'respondent', [f'R{i+1:02d}' for i in range(len(s))])
s = s.apply(lambda c: c.str.replace('’', "'", regex=False))
s.to_csv(f'{out}/survey_responses_anonymized.csv', index=False)

def funnel(d):
    n = len(d)
    steps = [('Heard of 311', (d.heard=='Yes').sum()),
             ('Knows it is for non-emergency problems', d.purpose.str.startswith('Reporting non-emergency').sum()),
             ('Knew 311 has an app', (d.knew_app=='Yes').sum()),
             ('Has reported a problem', (d.used=='Yes').sum()),
             ('Likely to use it next time', d.likely.isin(['Likely','Very likely']).sum())]
    return {'n': int(n), 'steps': [{'label': a, 'count': int(b)} for a, b in steps]}
fun = {'All respondents': funnel(s),
       'Lived there 1+ year': funnel(s[s.tenure=='1 year or more']),
       'Lived there <1 year': funnel(s[s.tenure=='Less than 1 year'])}

named = s[s.channel.isin(['Mobile app','Phone call','Website','Other'])]
sv_ch = named.channel.value_counts()
SV_TYPES = ['Trash or street cleaning','Noise or parking complaints','Potholes or street repair','Graffiti','Other']
picks = s[s.used_for != 'I have not used 311'].used_for.str.split(',')
sv_type = pd.Series([p for row in picks for p in row]).value_counts()

summary = {
  'raw_rows': raw_n, 'citywide_resident_share': citywide_res,
  'channel_counts_all': ch_all.to_dict(),
  'resident_channel_share': ch_res.to_dict(),
  'resident_type_share': type_res.to_dict(), 'resident_type_n': type_res_n.to_dict(),
  'neighborhoods': [{'nb': k, **{kk: (bool(v) if kk=='student' else float(v) if isinstance(v,(float,np.floating)) else int(v)) for kk, v in r.items()}} for k, r in nbt.iterrows()],
  'nb_excluded_rows': int((~nb_ok).sum()),
  'zip_rows_mapped': int(zd.zip.isin(keep).sum()), 'zip_missing': int((~zip_ok).sum()),
  'zips': zips, 'funnel': fun,
  'survey_channel': sv_ch.to_dict(), 'survey_channel_n': int(len(named)),
  'survey_types': sv_type.to_dict(), 'survey_type_respondents': int(len(picks)),
  'survey_barrier': s.barrier.value_counts().to_dict(),
  'survey_purpose': s.purpose.value_counts().to_dict(),
  'survey_likely': s.likely.value_counts().to_dict(),
  'survey_nb': s.neighborhood.value_counts().to_dict(),
  'survey_tenure': s.tenure.value_counts().to_dict(),
  'survey_experience': s.experience.value_counts().to_dict(),
}
json.dump(summary, open(f'{out}/summary.json','w'), indent=1, default=lambda o: o.item() if hasattr(o,'item') else str(o))
nbt.to_csv(f'{out}/neighborhood_resident_share_2024.csv')
print(json.dumps({k:v for k,v in summary.items() if k!='zips'}, indent=1, default=lambda o: o.item() if hasattr(o,'item') else str(o)))
print('zips', len(zips))
