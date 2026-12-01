"""Named controlled comparisons; only development evidence may select variants."""
from common import BASE

def configurations():
    registry = {
        'D3_cal': dict(method='D3', eta=1., horizon=60, diversify=True, predictor='bank25_initial_tas_midpoint_v1'),
    }
    return {name: {**BASE, 'execution_workers': 1, 'directional_budget':16, **conf}
            for name, conf in registry.items()}
