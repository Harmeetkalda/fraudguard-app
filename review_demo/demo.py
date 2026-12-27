"""Generate synthetic rows for a smoke test in a clean directory."""
import numpy as np
import pandas as pd
r = np.random.default_rng(42)
n = 4000
amt = r.exponential(80,n)
distance = r.exponential(40,n)
pd.DataFrame(dict(merchant=r.choice(['Amazon','Shop','Cafe'],n),
    category=r.choice(['grocery_pos','shopping_net','travel'],n),
    amt=amt,distance=distance,hour=r.integers(0,24,n),day=r.integers(1,29,n),
    month=r.integers(1,13,n),gender=r.choice(['M','F'],n),
    is_fraud=((amt+distance+r.normal(0,50,n))>320).astype(int)
)).to_csv('creditcard_fraud.csv',index=False,mode='x')
