"""wmi_audit: tested reference implementations of the audit techniques in
"World Model Interpretability: A Practical Guide" (v5).

Modules: probes (State), belief_diff / metamorphic (Law), gramian (Lever), edits / das (Intervention),
stake (Stake), surprise / disagreement (Trust), stats (intervals), adapters (model interface), oracle (spring-ball).
"""
from . import stats, probes, edits, das, belief_diff, gramian, metamorphic, surprise, disagreement, stake, adapters, oracle

__version__ = '0.5.0'
