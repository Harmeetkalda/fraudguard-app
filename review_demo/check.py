from streamlit.testing.v1 import AppTest
import pandas as pd
from features import fit_maps,transform
d = pd.read_csv('creditcard_fraud.csv').head(12)
maps = fit_maps(d)
d.loc[1,'merchant']='UNSEEN'
x = transform(d,maps)
assert x.loc[1,'merchant']==-1 and x.loc[0,'merchant']>=0
assert transform(d.head(1),maps).equals(x.head(1))
assert 'cc_num' not in x.columns
app=AppTest.from_file('fraudguard_app.py',default_timeout=60).run()
assert not app.exception
app.button[0].click().run()
assert not app.exception
for route in app.radio[0].options[1:]:
    app.radio[0].set_value(route).run()
    assert not app.exception
print("Checks passed")
from unittest.mock import patch
from io import StringIO
batch = d.drop(columns=['distance','is_fraud']).assign(lat=51.5,long=0,merch_lat=51.6,merch_long=0.1)
def upload(*args, **kwargs):
    return StringIO(batch.to_csv(index=False))
with patch("streamlit.file_uploader", side_effect=upload):
    app.radio[0].set_value(app.radio[0].options[1]).run()
    app.button[0].click().run()
    assert not app.exception and len(app.dataframe[-1].value)==len(batch)
    assert 'model_score' in app.dataframe[-1].value.columns
print('Batch scoring passed')
