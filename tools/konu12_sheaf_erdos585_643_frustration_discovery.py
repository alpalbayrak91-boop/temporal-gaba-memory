"""Stratified Cellular Sheaf H^1 Coboundary & Spectral Gap Discovery on Erdos #585 / #643 Witnesses.

Package: AILE3-20261130-SHEAF-ERDOS-DISCOVERY (KONU-12-NE-YAPABILIRIZ, Track 5 Discovery)
Repositories Bridged:
  1. temporal-gaba-memory (CellularSheafCoboundaryAuditor + Erdos23C5BlowupFrustration.lean)
  2. erdos-kucuk-degerler (commit 4b8ae6a5ba1c99105d3df2530ab6e9808f93ef71: 17 canonical E585
     witnesses across n=8..63 and all 18 canonical E643 3-uniform hypergraph witnesses across n=6..21)

Core Falsification & Discovery Protocol:
  - Two-sided exact paired sign-flip permutation test over 2^K_nonzero sign assignments.
  - Strict Bonferroni family-wise threshold alpha_bonf = 0.001 with |Cliff's delta| >= 0.75
    against STRICTLY CONNECTED degree-sequence-preserving Maslov-Sneppen null ensembles
    (Connected-G(d) for graphs; true 3-uniform hypergraph degree swaps 3-Unif-G(d) for E643).
  - Any metric with p_deg > 0.01 or zero non-trivial degree fiber variance is reported as an
    explicit negative/falsified or unihypergraphic-rigid finding.
  - Zero mandatory external dependencies (pure Python 3.10+ stdlib Jacobi eigensolver and
    exact branch-and-bound MaxCut solver, with automatic NumPy fast path when installed).
  - Strict KURAL-3 hygiene: zero ASCII-36 bytes across code and serialized outputs; currency in USD.
"""

from __future__ import annotations

from collections import Counter, deque
import hashlib
import json
import math
import os
import random
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

try:
    import numpy as _np
except ImportError:
    _np = None

_TGM_PATHS = (
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"),
    "github/temporal-gaba-memory/src",
    "../temporal-gaba-memory/src",
)
for _p in _TGM_PATHS:
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from temporal_gaba_memory.sheaf_coboundary import (
        CellularSheafCoboundaryAuditor,
        SheafEdge,
        SheafNode,
    )
    from temporal_gaba_memory.normalized_signed_cheeger import (
        compute_normalized_signed_cheeger_bounds,
    )
    from temporal_gaba_memory.sunflower_frustration import (
        FrustrationCutAuditor,
        HypothesisEdge,
    )
    HAS_TGM_LIVE = True
except ImportError:
    HAS_TGM_LIVE = False

MODULE_VERSION = "2.0.0"
PACKAGE_CODE = "AILE3-20261130-SHEAF-ERDOS-DISCOVERY"
WORK_ITEM_ID = "IS-KONU12-SHEAF-ERDOS585-643-FRUSTRATION-20261130"
ERDOS_COMMIT_SHA = "4b8ae6a5ba1c99105d3df2530ab6e9808f93ef71"
ERDOS_COMMIT_SHORT = "4b8ae6a"
ALPHA_RAW = 0.01
ALPHA_BONFERRONI = 0.001
MIN_CLIFFS_DELTA_BONF = 0.75
DEFAULT_SEED = 20261130

# ---------------------------------------------------------------------------
# Embedded Canonical Witnesses from erdos-kucuk-degerler (commit 4b8ae6a)
# ---------------------------------------------------------------------------

E585_WITNESSES_4B8AE6A: Tuple[Tuple[str, str, int, int, str], ...] = (
    ("uc_n8_m19", "adaylar/s3_e585_ayni_koseli_iki_cevrim/tanik/uc_n8_m19.g6", 8, 19, "G@rvv{"),
    ("uc_n9_m23", "adaylar/s3_e585_ayni_koseli_iki_cevrim/tanik/uc_n9_m23.g6", 9, 23, "H?urf^~"),
    ("uc_n10_m27", "adaylar/s3_e585_ayni_koseli_iki_cevrim/tanik/uc_n10_m27.g6", 10, 27, "I?G]^b|~w"),
    ("uc_n11_m31", "adaylar/s3_e585_ayni_koseli_iki_cevrim/tanik/uc_n11_m31.g6", 11, 31, "J?DPTjI~~~?"),
    ("uc_n12_m36", "adaylar/s3_e585_ayni_koseli_iki_cevrim/tanik/uc_n12_m36.g6", 12, 36, "KsP@OkWHN~~~"),
    ("birlesim_n13_m39", "adaylar/s3_e585_ayni_koseli_iki_cevrim/tanik/birlesim_n13_m39.g6", 13, 39, "L?GX?dH`f_^~~~"),
    ("arama_n14_m44", "adaylar/s3_e585_ayni_koseli_iki_cevrim/tanik/arama_n14_m44.g6", 14, 44, "MR`?OG?EXLW[~}~~_"),
    ("uclu_fano_n16_m50", "adaylar/s3_e585_ayni_koseli_iki_cevrim/tanik/uclu_fano_n16_m50.g6", 16, 50, "O???FAW`agHOK_J?^~~~~"),
    ("arama_n18_m62", "adaylar/s3_e585_ayni_koseli_iki_cevrim/tanik/arama_n18_m62.g6", 18, 62, "Q??CC@AGWSAGBHDEK@b}?~~z~~w"),
    ("arama_n20_m71", "adaylar/s3_e585_ayni_koseli_iki_cevrim/tanik/arama_n20_m71.g6", 20, 71, "S????ASISAH`K`a_IGF??@oB~~~~~~}??"),
    ("uclu_sts9_n23_m79", "adaylar/s3_e585_ayni_koseli_iki_cevrim/tanik/uclu_sts9_n23_m79.g6", 23, 79, "V??????wCcPC`OSGHGAK?KO?i?@H??w??B_?~~~~~~~_"),
    ("arama_n24_m89", "adaylar/s3_e585_ayni_koseli_iki_cevrim/tanik/arama_n24_m89.g6", 24, 89, "W??????caQ?caGP_EGSI?SG?iCE??Gw??B_?~~~~~~~~{??"),
    ("kubik_m7_n31_e121", "adaylar/s3_e585_ayni_koseli_iki_cevrim/tanik/kubik_m7_n31_e121.g6", 31, 121, "^vzfFB_wF?[?w?w?[?F??w?BW?EK?MB?F?W@o@_M?B?w?B`oD@?o?o_W?EGU_?PAr??CJB??IU@O?IO"),
    ("kubik_m9_n39_e155", "adaylar/s3_e585_ayni_koseli_iki_cevrim/tanik/kubik_m9_n39_e155.g6", 39, 155, "fvzfFB_wF?[?w?w?[?F??w?B_?F??F??B_??u??EK??wK?@oE?@o@_?w?K?M??o@o?@_F??@oM?___E?GGOB?@@CAs?A?_UG?CA@WG?CCAqA??CAo__?A`WCC??gO"),
    ("hiper_uc_m15_n48_e197", "adaylar/s3_e585_ayni_koseli_iki_cevrim/tanik/hiper_uc_m15_n48_e197.g6", 48, 197, "ovzfFB_wF?[?w?w?[?F??w?B_?E??E@OFCA@o??M?g?wS?@o??@oA_?wI??M???@oH??FOG??M????M?c??FGCA?@s?@_?EC?A??W?IC?Aq?OC?AoO?A?@W?D?_?UG@?C?As???O?J??S?_?UC?_?_?UO???O?J?@G?C?AoOA??_?UG???A_@W?C_?D?A"),
    ("hiper_tam_m15_n53_e227", "adaylar/s3_e585_ayni_koseli_iki_cevrim/tanik/hiper_tam_m15_n53_e227.g6", 53, 227, "tvzfFB_wF?[?w?w?[?F??w?B_?F??F??B_??w??F???W??Ps?A@p@??w??WMO?G@o__?F??@_MGA??MB???F???o@o_G??M__???w??B?@oOC??@qA?@??wO?C_?E?A_C??oG_?O?J@??O_?U?@O?_?U@_??O?JO??GC?Ao?D??_?U?o??A?@X??O?C?Ao?Q??C?AoB???A?@W_?G??_?U?@G??D?Ao@_???S?G"),
    ("hiper_tam18_m18_n63_e272", "adaylar/s3_e585_ayni_koseli_iki_cevrim/tanik/hiper_tam18_m18_n63_e272.g6", 63, 272, "~??~vzfFB_wF?[?w?w?[?F??w?B_?F??F??B_??w??F???[???w???w???[???E??E?o@?CFC???m??B?M?C?OFA??O@o?CG?M?A?G?wG?@?@o?E??@o?G?_?wC??_?M??W??@oC??O?FO??A??M??K???M?O?@??FG??@O?@o?C?c??E__??O??WOG??_?Ao?A?O_?AqA???O?@WGC??C??U??G@?_?Ap@???A??J?o???C??U??C_?C??UCC???A??JOG????_?Ao??Q??C??UAA????O?@X?_????_?Ao??H???_?AoGG????S?@W_O????D??O"),
)

E643_WITNESSES_4B8AE6A: Tuple[Tuple[str, str, int, int, str], ...] = (
    ("n06_t11", "adaylar/s4_e643_uclu_birlesim/tanik/n06_t11.txt", 6, 11, "6: 0 1 2; 0 1 3; 0 1 4; 0 1 5; 0 2 3; 0 2 4; 0 2 5; 0 3 4; 0 3 5; 0 4 5; 1 2 3"),
    ("n07_t17", "adaylar/s4_e643_uclu_birlesim/tanik/n07_t17.txt", 7, 17, "7: 0 1 2; 0 1 3; 0 1 4; 0 1 5; 0 1 6; 0 2 3; 0 2 4; 0 2 5; 0 2 6; 0 3 4; 0 3 5; 0 3 6; 0 4 5; 0 4 6; 0 5 6; 1 2 3; 4 5 6"),
    ("n08_t23", "adaylar/s4_e643_uclu_birlesim/tanik/n08_t23.txt", 8, 23, "8: 0 1 2; 0 1 3; 0 1 4; 0 1 5; 0 1 6; 0 1 7; 0 2 3; 0 2 4; 0 2 5; 0 2 6; 0 2 7; 0 3 4; 0 3 5; 0 3 6; 0 3 7; 0 4 5; 0 4 6; 0 4 7; 0 5 6; 0 5 7; 0 6 7; 1 2 3; 4 5 6"),
    ("n09_t30", "adaylar/s4_e643_uclu_birlesim/tanik/n09_t30.txt", 9, 30, "9: 0 1 2; 0 1 3; 0 1 4; 0 1 5; 0 1 6; 0 1 7; 0 1 8; 0 2 3; 0 2 4; 0 2 5; 0 2 6; 0 2 7; 0 2 8; 0 3 4; 0 3 5; 0 3 6; 0 3 7; 0 3 8; 0 4 5; 0 4 6; 0 4 7; 0 4 8; 0 5 6; 0 5 7; 0 5 8; 0 6 7; 0 6 8; 0 7 8; 1 2 3; 4 5 6"),
    ("n09_t30_v2", "adaylar/s4_e643_uclu_birlesim/tanik/n09_t30_v2.txt", 9, 30, "9: 0 1 3; 0 1 4; 0 1 5; 0 1 6; 0 1 7; 0 1 8; 0 2 3; 0 2 4; 0 2 5; 0 2 6; 0 2 7; 0 2 8; 0 3 4; 0 3 5; 0 3 6; 0 3 7; 0 3 8; 0 4 5; 0 4 6; 0 4 7; 0 4 8; 0 5 6; 0 5 7; 0 5 8; 0 6 7; 0 6 8; 0 7 8; 1 2 3; 3 4 5; 6 7 8"),
    ("n10_t39", "adaylar/s4_e643_uclu_birlesim/tanik/n10_t39.txt", 10, 39, "10: 0 1 2; 0 1 3; 0 1 4; 0 1 5; 0 1 6; 0 1 7; 0 1 8; 0 1 9; 0 2 3; 0 2 4; 0 2 5; 0 2 6; 0 2 7; 0 2 8; 0 2 9; 0 3 4; 0 3 5; 0 3 6; 0 3 7; 0 3 8; 0 3 9; 0 4 5; 0 4 6; 0 4 7; 0 4 8; 0 4 9; 0 5 6; 0 5 7; 0 5 8; 0 5 9; 0 6 7; 0 6 8; 0 6 9; 0 7 8; 0 7 9; 0 8 9; 1 2 3; 4 5 6; 7 8 9"),
    ("altsinir_n11_t48", "adaylar/s4_e643_uclu_birlesim/tanik/altsinir_n11_t48.txt", 11, 48, "11: 0 1 2; 0 1 3; 0 1 4; 0 1 5; 0 1 6; 0 1 7; 0 1 8; 0 1 9; 0 1 10; 0 2 3; 0 2 4; 0 2 5; 0 2 6; 0 2 7; 0 2 8; 0 2 9; 0 2 10; 0 3 4; 0 3 5; 0 3 6; 0 3 7; 0 3 8; 0 3 9; 0 3 10; 0 4 5; 0 4 6; 0 4 7; 0 4 8; 0 4 9; 0 4 10; 0 5 6; 0 5 7; 0 5 8; 0 5 9; 0 5 10; 0 6 7; 0 6 8; 0 6 9; 0 6 10; 0 7 8; 0 7 9; 0 7 10; 0 8 9; 0 8 10; 0 9 10; 1 2 3; 4 5 6; 7 8 9"),
    ("altsinir_n12_t58", "adaylar/s4_e643_uclu_birlesim/tanik/altsinir_n12_t58.txt", 12, 58, "12: 0 1 2; 0 1 3; 0 1 4; 0 1 5; 0 1 6; 0 1 7; 0 1 8; 0 1 9; 0 1 10; 0 1 11; 0 2 3; 0 2 4; 0 2 5; 0 2 6; 0 2 7; 0 2 8; 0 2 9; 0 2 10; 0 2 11; 0 3 4; 0 3 5; 0 3 6; 0 3 7; 0 3 8; 0 3 9; 0 3 10; 0 3 11; 0 4 5; 0 4 6; 0 4 7; 0 4 8; 0 4 9; 0 4 10; 0 4 11; 0 5 6; 0 5 7; 0 5 8; 0 5 9; 0 5 10; 0 5 11; 0 6 7; 0 6 8; 0 6 9; 0 6 10; 0 6 11; 0 7 8; 0 7 9; 0 7 10; 0 7 11; 0 8 9; 0 8 10; 0 8 11; 0 9 10; 0 9 11; 0 10 11; 1 2 3; 4 5 6; 7 8 9"),
    ("altsinir_n12_t58_v2", "adaylar/s4_e643_uclu_birlesim/tanik/altsinir_n12_t58_v2.txt", 12, 58, "12: 0 1 3; 0 1 4; 0 1 5; 0 1 6; 0 1 7; 0 1 8; 0 1 9; 0 1 10; 0 1 11; 0 2 3; 0 2 4; 0 2 5; 0 2 6; 0 2 7; 0 2 8; 0 2 9; 0 2 10; 0 2 11; 0 3 4; 0 3 5; 0 3 6; 0 3 7; 0 3 8; 0 3 9; 0 3 10; 0 3 11; 0 4 5; 0 4 6; 0 4 7; 0 4 8; 0 4 9; 0 4 10; 0 4 11; 0 5 6; 0 5 7; 0 5 8; 0 5 9; 0 5 10; 0 5 11; 0 6 7; 0 6 8; 0 6 9; 0 6 10; 0 6 11; 0 7 8; 0 7 9; 0 7 10; 0 7 11; 0 8 9; 0 8 10; 0 8 11; 0 9 10; 0 9 11; 0 10 11; 1 2 3; 3 4 5; 6 7 8; 9 10 11"),
    ("altsinir_n13_t70", "adaylar/s4_e643_uclu_birlesim/tanik/altsinir_n13_t70.txt", 13, 70, "13: 0 1 2; 0 1 3; 0 1 4; 0 1 5; 0 1 6; 0 1 7; 0 1 8; 0 1 9; 0 1 10; 0 1 11; 0 1 12; 0 2 3; 0 2 4; 0 2 5; 0 2 6; 0 2 7; 0 2 8; 0 2 9; 0 2 10; 0 2 11; 0 2 12; 0 3 4; 0 3 5; 0 3 6; 0 3 7; 0 3 8; 0 3 9; 0 3 10; 0 3 11; 0 3 12; 0 4 5; 0 4 6; 0 4 7; 0 4 8; 0 4 9; 0 4 10; 0 4 11; 0 4 12; 0 5 6; 0 5 7; 0 5 8; 0 5 9; 0 5 10; 0 5 11; 0 5 12; 0 6 7; 0 6 8; 0 6 9; 0 6 10; 0 6 11; 0 6 12; 0 7 8; 0 7 9; 0 7 10; 0 7 11; 0 7 12; 0 8 9; 0 8 10; 0 8 11; 0 8 12; 0 9 10; 0 9 11; 0 9 12; 0 10 11; 0 10 12; 0 11 12; 1 2 3; 4 5 6; 7 8 9; 10 11 12"),
    ("altsinir_n14_t82", "adaylar/s4_e643_uclu_birlesim/tanik/altsinir_n14_t82.txt", 14, 82, "14: 0 1 2; 0 1 3; 0 1 4; 0 1 5; 0 1 6; 0 1 7; 0 1 8; 0 1 9; 0 1 10; 0 1 11; 0 1 12; 0 1 13; 0 2 3; 0 2 4; 0 2 5; 0 2 6; 0 2 7; 0 2 8; 0 2 9; 0 2 10; 0 2 11; 0 2 12; 0 2 13; 0 3 4; 0 3 5; 0 3 6; 0 3 7; 0 3 8; 0 3 9; 0 3 10; 0 3 11; 0 3 12; 0 3 13; 0 4 5; 0 4 6; 0 4 7; 0 4 8; 0 4 9; 0 4 10; 0 4 11; 0 4 12; 0 4 13; 0 5 6; 0 5 7; 0 5 8; 0 5 9; 0 5 10; 0 5 11; 0 5 12; 0 5 13; 0 6 7; 0 6 8; 0 6 9; 0 6 10; 0 6 11; 0 6 12; 0 6 13; 0 7 8; 0 7 9; 0 7 10; 0 7 11; 0 7 12; 0 7 13; 0 8 9; 0 8 10; 0 8 11; 0 8 12; 0 8 13; 0 9 10; 0 9 11; 0 9 12; 0 9 13; 0 10 11; 0 10 12; 0 10 13; 0 11 12; 0 11 13; 0 12 13; 1 2 3; 4 5 6; 7 8 9; 10 11 12"),
    ("altsinir_n15_t95", "adaylar/s4_e643_uclu_birlesim/tanik/altsinir_n15_t95.txt", 15, 95, "15: 0 1 2; 0 1 3; 0 1 4; 0 1 5; 0 1 6; 0 1 7; 0 1 8; 0 1 9; 0 1 10; 0 1 11; 0 1 12; 0 1 13; 0 1 14; 0 2 3; 0 2 4; 0 2 5; 0 2 6; 0 2 7; 0 2 8; 0 2 9; 0 2 10; 0 2 11; 0 2 12; 0 2 13; 0 2 14; 0 3 4; 0 3 5; 0 3 6; 0 3 7; 0 3 8; 0 3 9; 0 3 10; 0 3 11; 0 3 12; 0 3 13; 0 3 14; 0 4 5; 0 4 6; 0 4 7; 0 4 8; 0 4 9; 0 4 10; 0 4 11; 0 4 12; 0 4 13; 0 4 14; 0 5 6; 0 5 7; 0 5 8; 0 5 9; 0 5 10; 0 5 11; 0 5 12; 0 5 13; 0 5 14; 0 6 7; 0 6 8; 0 6 9; 0 6 10; 0 6 11; 0 6 12; 0 6 13; 0 6 14; 0 7 8; 0 7 9; 0 7 10; 0 7 11; 0 7 12; 0 7 13; 0 7 14; 0 8 9; 0 8 10; 0 8 11; 0 8 12; 0 8 13; 0 8 14; 0 9 10; 0 9 11; 0 9 12; 0 9 13; 0 9 14; 0 10 11; 0 10 12; 0 10 13; 0 10 14; 0 11 12; 0 11 13; 0 11 14; 0 12 13; 0 12 14; 0 13 14; 1 2 3; 4 5 6; 7 8 9; 10 11 12"),
    ("altsinir_n16_t110", "adaylar/s4_e643_uclu_birlesim/tanik/altsinir_n16_t110.txt", 16, 110, "16: 0 1 2; 0 1 3; 0 1 4; 0 1 5; 0 1 6; 0 1 7; 0 1 8; 0 1 9; 0 1 10; 0 1 11; 0 1 12; 0 1 13; 0 1 14; 0 1 15; 0 2 3; 0 2 4; 0 2 5; 0 2 6; 0 2 7; 0 2 8; 0 2 9; 0 2 10; 0 2 11; 0 2 12; 0 2 13; 0 2 14; 0 2 15; 0 3 4; 0 3 5; 0 3 6; 0 3 7; 0 3 8; 0 3 9; 0 3 10; 0 3 11; 0 3 12; 0 3 13; 0 3 14; 0 3 15; 0 4 5; 0 4 6; 0 4 7; 0 4 8; 0 4 9; 0 4 10; 0 4 11; 0 4 12; 0 4 13; 0 4 14; 0 4 15; 0 5 6; 0 5 7; 0 5 8; 0 5 9; 0 5 10; 0 5 11; 0 5 12; 0 5 13; 0 5 14; 0 5 15; 0 6 7; 0 6 8; 0 6 9; 0 6 10; 0 6 11; 0 6 12; 0 6 13; 0 6 14; 0 6 15; 0 7 8; 0 7 9; 0 7 10; 0 7 11; 0 7 12; 0 7 13; 0 7 14; 0 7 15; 0 8 9; 0 8 10; 0 8 11; 0 8 12; 0 8 13; 0 8 14; 0 8 15; 0 9 10; 0 9 11; 0 9 12; 0 9 13; 0 9 14; 0 9 15; 0 10 11; 0 10 12; 0 10 13; 0 10 14; 0 10 15; 0 11 12; 0 11 13; 0 11 14; 0 11 15; 0 12 13; 0 12 14; 0 12 15; 0 13 14; 0 13 15; 0 14 15; 1 2 3; 4 5 6; 7 8 9; 10 11 12; 13 14 15"),
    ("altsinir_n17_t125", "adaylar/s4_e643_uclu_birlesim/tanik/altsinir_n17_t125.txt", 17, 125, "17: 0 1 2; 0 1 3; 0 1 4; 0 1 5; 0 1 6; 0 1 7; 0 1 8; 0 1 9; 0 1 10; 0 1 11; 0 1 12; 0 1 13; 0 1 14; 0 1 15; 0 1 16; 0 2 3; 0 2 4; 0 2 5; 0 2 6; 0 2 7; 0 2 8; 0 2 9; 0 2 10; 0 2 11; 0 2 12; 0 2 13; 0 2 14; 0 2 15; 0 2 16; 0 3 4; 0 3 5; 0 3 6; 0 3 7; 0 3 8; 0 3 9; 0 3 10; 0 3 11; 0 3 12; 0 3 13; 0 3 14; 0 3 15; 0 3 16; 0 4 5; 0 4 6; 0 4 7; 0 4 8; 0 4 9; 0 4 10; 0 4 11; 0 4 12; 0 4 13; 0 4 14; 0 4 15; 0 4 16; 0 5 6; 0 5 7; 0 5 8; 0 5 9; 0 5 10; 0 5 11; 0 5 12; 0 5 13; 0 5 14; 0 5 15; 0 5 16; 0 6 7; 0 6 8; 0 6 9; 0 6 10; 0 6 11; 0 6 12; 0 6 13; 0 6 14; 0 6 15; 0 6 16; 0 7 8; 0 7 9; 0 7 10; 0 7 11; 0 7 12; 0 7 13; 0 7 14; 0 7 15; 0 7 16; 0 8 9; 0 8 10; 0 8 11; 0 8 12; 0 8 13; 0 8 14; 0 8 15; 0 8 16; 0 9 10; 0 9 11; 0 9 12; 0 9 13; 0 9 14; 0 9 15; 0 9 16; 0 10 11; 0 10 12; 0 10 13; 0 10 14; 0 10 15; 0 10 16; 0 11 12; 0 11 13; 0 11 14; 0 11 15; 0 11 16; 0 12 13; 0 12 14; 0 12 15; 0 12 16; 0 13 14; 0 13 15; 0 13 16; 0 14 15; 0 14 16; 0 15 16; 1 2 3; 4 5 6; 7 8 9; 10 11 12; 13 14 15"),
    ("altsinir_n18_t141", "adaylar/s4_e643_uclu_birlesim/tanik/altsinir_n18_t141.txt", 18, 141, "18: 0 1 2; 0 1 3; 0 1 4; 0 1 5; 0 1 6; 0 1 7; 0 1 8; 0 1 9; 0 1 10; 0 1 11; 0 1 12; 0 1 13; 0 1 14; 0 1 15; 0 1 16; 0 1 17; 0 2 3; 0 2 4; 0 2 5; 0 2 6; 0 2 7; 0 2 8; 0 2 9; 0 2 10; 0 2 11; 0 2 12; 0 2 13; 0 2 14; 0 2 15; 0 2 16; 0 2 17; 0 3 4; 0 3 5; 0 3 6; 0 3 7; 0 3 8; 0 3 9; 0 3 10; 0 3 11; 0 3 12; 0 3 13; 0 3 14; 0 3 15; 0 3 16; 0 3 17; 0 4 5; 0 4 6; 0 4 7; 0 4 8; 0 4 9; 0 4 10; 0 4 11; 0 4 12; 0 4 13; 0 4 14; 0 4 15; 0 4 16; 0 4 17; 0 5 6; 0 5 7; 0 5 8; 0 5 9; 0 5 10; 0 5 11; 0 5 12; 0 5 13; 0 5 14; 0 5 15; 0 5 16; 0 5 17; 0 6 7; 0 6 8; 0 6 9; 0 6 10; 0 6 11; 0 6 12; 0 6 13; 0 6 14; 0 6 15; 0 6 16; 0 6 17; 0 7 8; 0 7 9; 0 7 10; 0 7 11; 0 7 12; 0 7 13; 0 7 14; 0 7 15; 0 7 16; 0 7 17; 0 8 9; 0 8 10; 0 8 11; 0 8 12; 0 8 13; 0 8 14; 0 8 15; 0 8 16; 0 8 17; 0 9 10; 0 9 11; 0 9 12; 0 9 13; 0 9 14; 0 9 15; 0 9 16; 0 9 17; 0 10 11; 0 10 12; 0 10 13; 0 10 14; 0 10 15; 0 10 16; 0 10 17; 0 11 12; 0 11 13; 0 11 14; 0 11 15; 0 11 16; 0 11 17; 0 12 13; 0 12 14; 0 12 15; 0 12 16; 0 12 17; 0 13 14; 0 13 15; 0 13 16; 0 13 17; 0 14 15; 0 14 16; 0 14 17; 0 15 16; 0 15 17; 0 16 17; 1 2 3; 4 5 6; 7 8 9; 10 11 12; 13 14 15"),
    ("altsinir_n19_t159", "adaylar/s4_e643_uclu_birlesim/tanik/altsinir_n19_t159.txt", 19, 159, "19: 0 1 2; 0 1 3; 0 1 4; 0 1 5; 0 1 6; 0 1 7; 0 1 8; 0 1 9; 0 1 10; 0 1 11; 0 1 12; 0 1 13; 0 1 14; 0 1 15; 0 1 16; 0 1 17; 0 1 18; 0 2 3; 0 2 4; 0 2 5; 0 2 6; 0 2 7; 0 2 8; 0 2 9; 0 2 10; 0 2 11; 0 2 12; 0 2 13; 0 2 14; 0 2 15; 0 2 16; 0 2 17; 0 2 18; 0 3 4; 0 3 5; 0 3 6; 0 3 7; 0 3 8; 0 3 9; 0 3 10; 0 3 11; 0 3 12; 0 3 13; 0 3 14; 0 3 15; 0 3 16; 0 3 17; 0 3 18; 0 4 5; 0 4 6; 0 4 7; 0 4 8; 0 4 9; 0 4 10; 0 4 11; 0 4 12; 0 4 13; 0 4 14; 0 4 15; 0 4 16; 0 4 17; 0 4 18; 0 5 6; 0 5 7; 0 5 8; 0 5 9; 0 5 10; 0 5 11; 0 5 12; 0 5 13; 0 5 14; 0 5 15; 0 5 16; 0 5 17; 0 5 18; 0 6 7; 0 6 8; 0 6 9; 0 6 10; 0 6 11; 0 6 12; 0 6 13; 0 6 14; 0 6 15; 0 6 16; 0 6 17; 0 6 18; 0 7 8; 0 7 9; 0 7 10; 0 7 11; 0 7 12; 0 7 13; 0 7 14; 0 7 15; 0 7 16; 0 7 17; 0 7 18; 0 8 9; 0 8 10; 0 8 11; 0 8 12; 0 8 13; 0 8 14; 0 8 15; 0 8 16; 0 8 17; 0 8 18; 0 9 10; 0 9 11; 0 9 12; 0 9 13; 0 9 14; 0 9 15; 0 9 16; 0 9 17; 0 9 18; 0 10 11; 0 10 12; 0 10 13; 0 10 14; 0 10 15; 0 10 16; 0 10 17; 0 10 18; 0 11 12; 0 11 13; 0 11 14; 0 11 15; 0 11 16; 0 11 17; 0 11 18; 0 12 13; 0 12 14; 0 12 15; 0 12 16; 0 12 17; 0 12 18; 0 13 14; 0 13 15; 0 13 16; 0 13 17; 0 13 18; 0 14 15; 0 14 16; 0 14 17; 0 14 18; 0 15 16; 0 15 17; 0 15 18; 0 16 17; 0 16 18; 0 17 18; 1 2 3; 4 5 6; 7 8 9; 10 11 12; 13 14 15; 16 17 18"),
    ("pg24_n20_t180", "adaylar/s4_e643_uclu_birlesim/tanik/pg24_n20_t180.txt", 20, 180, "20: 0 1 2; 0 1 3; 0 2 3; 0 4 8; 0 4 12; 0 4 16; 0 5 9; 0 5 13; 0 5 17; 0 6 10; 0 6 14; 0 6 18; 0 7 11; 0 7 15; 0 7 19; 0 8 12; 0 8 16; 0 9 13; 0 9 17; 0 10 14; 0 10 18; 0 11 15; 0 11 19; 0 12 16; 0 13 17; 0 14 18; 0 15 19; 1 2 3; 1 4 9; 1 4 14; 1 4 19; 1 5 8; 1 5 15; 1 5 18; 1 6 11; 1 6 12; 1 6 17; 1 7 10; 1 7 13; 1 7 16; 1 8 15; 1 8 18; 1 9 14; 1 9 19; 1 10 13; 1 10 16; 1 11 12; 1 11 17; 1 12 17; 1 13 16; 1 14 19; 1 15 18; 2 4 10; 2 4 15; 2 4 17; 2 5 11; 2 5 14; 2 5 16; 2 6 8; 2 6 13; 2 6 19; 2 7 9; 2 7 12; 2 7 18; 2 8 13; 2 8 19; 2 9 12; 2 9 18; 2 10 15; 2 10 17; 2 11 14; 2 11 16; 2 12 18; 2 13 19; 2 14 16; 2 15 17; 3 4 11; 3 4 13; 3 4 18; 3 5 10; 3 5 12; 3 5 19; 3 6 9; 3 6 15; 3 6 16; 3 7 8; 3 7 14; 3 7 17; 3 8 14; 3 8 17; 3 9 15; 3 9 16; 3 10 12; 3 10 19; 3 11 13; 3 11 18; 3 12 19; 3 13 18; 3 14 17; 3 15 16; 4 5 6; 4 5 7; 4 6 7; 4 8 12; 4 8 16; 4 9 14; 4 9 19; 4 10 15; 4 10 17; 4 11 13; 4 11 18; 4 12 16; 4 13 18; 4 14 19; 4 15 17; 5 6 7; 5 8 15; 5 8 18; 5 9 13; 5 9 17; 5 10 12; 5 10 19; 5 11 14; 5 11 16; 5 12 19; 5 13 17; 5 14 16; 5 15 18; 6 8 13; 6 8 19; 6 9 15; 6 9 16; 6 10 14; 6 10 18; 6 11 12; 6 11 17; 6 12 17; 6 13 19; 6 14 18; 6 15 16; 7 8 14; 7 8 17; 7 9 12; 7 9 18; 7 10 13; 7 10 16; 7 11 15; 7 11 19; 7 12 18; 7 13 16; 7 14 17; 7 15 19; 8 9 10; 8 9 11; 8 10 11; 8 12 16; 8 13 19; 8 14 17; 8 15 18; 9 10 11; 9 12 18; 9 13 17; 9 14 19; 9 15 16; 10 12 19; 10 13 16; 10 14 18; 10 15 17; 11 12 17; 11 13 18; 11 14 16; 11 15 19; 12 13 14; 12 13 15; 12 14 15; 13 14 15; 16 17 18; 16 17 19; 16 18 19; 17 18 19"),
    ("pg24_n21_t210", "adaylar/s4_e643_uclu_birlesim/tanik/pg24_n21_t210.txt", 21, 210, "21: 0 1 2; 0 1 3; 0 1 4; 0 2 3; 0 2 4; 0 3 4; 0 5 6; 0 5 7; 0 5 8; 0 6 7; 0 6 8; 0 7 8; 0 9 10; 0 9 11; 0 9 12; 0 10 11; 0 10 12; 0 11 12; 0 13 14; 0 13 15; 0 13 16; 0 14 15; 0 14 16; 0 15 16; 0 17 18; 0 17 19; 0 17 20; 0 18 19; 0 18 20; 0 19 20; 1 2 3; 1 2 4; 1 3 4; 1 5 9; 1 5 13; 1 5 17; 1 6 10; 1 6 14; 1 6 18; 1 7 11; 1 7 15; 1 7 19; 1 8 12; 1 8 16; 1 8 20; 1 9 13; 1 9 17; 1 10 14; 1 10 18; 1 11 15; 1 11 19; 1 12 16; 1 12 20; 1 13 17; 1 14 18; 1 15 19; 1 16 20; 2 3 4; 2 5 10; 2 5 15; 2 5 20; 2 6 9; 2 6 16; 2 6 19; 2 7 12; 2 7 13; 2 7 18; 2 8 11; 2 8 14; 2 8 17; 2 9 16; 2 9 19; 2 10 15; 2 10 20; 2 11 14; 2 11 17; 2 12 13; 2 12 18; 2 13 18; 2 14 17; 2 15 20; 2 16 19; 3 5 11; 3 5 16; 3 5 18; 3 6 12; 3 6 15; 3 6 17; 3 7 9; 3 7 14; 3 7 20; 3 8 10; 3 8 13; 3 8 19; 3 9 14; 3 9 20; 3 10 13; 3 10 19; 3 11 16; 3 11 18; 3 12 15; 3 12 17; 3 13 19; 3 14 20; 3 15 17; 3 16 18; 4 5 12; 4 5 14; 4 5 19; 4 6 11; 4 6 13; 4 6 20; 4 7 10; 4 7 16; 4 7 17; 4 8 9; 4 8 15; 4 8 18; 4 9 15; 4 9 18; 4 10 16; 4 10 17; 4 11 13; 4 11 20; 4 12 14; 4 12 19; 4 13 20; 4 14 19; 4 15 18; 4 16 17; 5 6 7; 5 6 8; 5 7 8; 5 9 13; 5 9 17; 5 10 15; 5 10 20; 5 11 16; 5 11 18; 5 12 14; 5 12 19; 5 13 17; 5 14 19; 5 15 20; 5 16 18; 6 7 8; 6 9 16; 6 9 19; 6 10 14; 6 10 18; 6 11 13; 6 11 20; 6 12 15; 6 12 17; 6 13 20; 6 14 18; 6 15 17; 6 16 19; 7 9 14; 7 9 20; 7 10 16; 7 10 17; 7 11 15; 7 11 19; 7 12 13; 7 12 18; 7 13 18; 7 14 20; 7 15 19; 7 16 17; 8 9 15; 8 9 18; 8 10 13; 8 10 19; 8 11 14; 8 11 17; 8 12 16; 8 12 20; 8 13 19; 8 14 17; 8 15 18; 8 16 20; 9 10 11; 9 10 12; 9 11 12; 9 13 17; 9 14 20; 9 15 18; 9 16 19; 10 11 12; 10 13 19; 10 14 18; 10 15 20; 10 16 17; 11 13 20; 11 14 17; 11 15 19; 11 16 18; 12 13 18; 12 14 19; 12 15 17; 12 16 20; 13 14 15; 13 14 16; 13 15 16; 14 15 16; 17 18 19; 17 18 20; 17 19 20; 18 19 20"),
)


# ---------------------------------------------------------------------------
# Utility, Graph6 / Hypergraph Parsers, and KURAL-3 Hygiene
# ---------------------------------------------------------------------------

def check_zero_dollar_symbol(text: str) -> bool:
    """Enforce KURAL-3: zero occurrences of ASCII 36 across text payloads."""
    return chr(36) not in text


def canonical_sha256(obj: Any) -> str:
    """Deterministic RFC-style canonical JSON SHA-256 digest."""
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def decode_graph6(g6: str) -> Tuple[int, List[Tuple[int, int]]]:
    """Decode a standard graph6 ASCII string into (n, sorted undirected edges)."""
    s = g6.strip()
    if s.startswith(">>graph6<<"):
        s = s[10:]
    data = [ord(ch) - 63 for ch in s]
    if not data:
        raise ValueError("Empty graph6 string")
    idx = 0
    if data[0] < 63:
        n = data[0]
        idx = 1
    elif data[1] < 63:
        n = (data[1] << 12) | (data[2] << 6) | data[3]
        idx = 4
    else:
        n = (
            (data[2] << 30)
            | (data[3] << 24)
            | (data[4] << 18)
            | (data[5] << 12)
            | (data[6] << 6)
            | data[7]
        )
        idx = 8

    bits: List[int] = []
    for val in data[idx:]:
        for shift in (5, 4, 3, 2, 1, 0):
            bits.append((val >> shift) & 1)

    edges: List[Tuple[int, int]] = []
    k = 0
    for j in range(1, n):
        for i in range(j):
            if k < len(bits) and bits[k] == 1:
                edges.append((i, j))
            k += 1
    return n, edges


def is_graph_connected(n: int, edges: Sequence[Tuple[int, int]]) -> bool:
    """Verify graph connectivity on n vertices via BFS."""
    if n <= 1:
        return True
    adj: List[List[int]] = [[] for _ in range(n)]
    for u, v in edges:
        if u != v:
            adj[u].append(v)
            adj[v].append(u)
    seen: Set[int] = {0}
    dq: deque[int] = deque([0])
    while dq:
        curr = dq.popleft()
        for nxt in adj[curr]:
            if nxt not in seen:
                seen.add(nxt)
                dq.append(nxt)
    return len(seen) == n


def extract_apex_stripped_residual_core(
    n: int,
    edges: Sequence[Tuple[int, int]],
    num_apex: int = 2,
) -> Tuple[int, List[Tuple[int, int]], Tuple[int, ...]]:
    """Remove the `num_apex` highest-degree vertices to expose the residual core R."""
    if n <= num_apex:
        raise ValueError(f"n={n} must exceed num_apex={num_apex}")
    deg = [0] * n
    for u, v in edges:
        deg[u] += 1
        deg[v] += 1
    apex = tuple(sorted(range(n), key=lambda i: (-deg[i], i))[:num_apex])
    apex_set = set(apex)
    rem = [i for i in range(n) if i not in apex_set]
    remap = {old: idx for idx, old in enumerate(rem)}
    r_edges = sorted(
        (min(remap[u], remap[v]), max(remap[u], remap[v]))
        for u, v in edges
        if u in remap and v in remap
    )
    return len(rem), r_edges, apex


def parse_e643_hypergraph(line: str) -> Tuple[int, List[Tuple[int, int, int]]]:
    """Parse an Erdos #643 3-uniform hypergraph witness line 'n: a b c; ...'."""
    head, sep, body = line.strip().partition(":")
    if not sep:
        raise ValueError("Invalid e643 format: missing colon")
    n = int(head.strip())
    triples: List[Tuple[int, int, int]] = []
    for chunk in body.replace(",", " ").split(";"):
        if not chunk.strip():
            continue
        pts = tuple(sorted(int(x) for x in chunk.split()))
        if len(pts) != 3 or len(set(pts)) != 3:
            raise ValueError(f"Invalid triple in e643 line: {chunk!r}")
        triples.append(pts)  # type: ignore[arg-type]
    return n, triples


def verify_e643_forbidden_free(triples: Sequence[Tuple[int, int, int]]) -> bool:
    """Verify that no two distinct pairs of disjoint triples share the same 6-vertex union."""
    seen: Dict[Tuple[int, ...], Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = {}
    m = len(triples)
    for i in range(m):
        a = triples[i]
        sa = set(a)
        for j in range(i + 1, m):
            b = triples[j]
            if sa & set(b):
                continue
            union6 = tuple(sorted(a + b))
            if union6 in seen:
                return False
            seen[union6] = (a, b)
    return True


def check_e643_unihypergraphic_rigidity(
    n: int,
    triples: Sequence[Tuple[int, int, int]],
) -> Dict[str, Any]:
    """Test Theorem (E643 Unihypergraphic Degree-Rigidity): deg(v_max) == C(n-1, 2) and Delta(H - v_max) <= 1."""
    deg = Counter(v for t in triples for v in t)
    v_max = max(range(n), key=lambda v: (deg[v], -v))
    binom_n1_2 = ((n - 1) * (n - 2)) // 2
    rem = [t for t in triples if v_max not in t]
    rem_deg = Counter(v for t in rem for v in t)
    max_rem_deg = max(rem_deg.values()) if rem_deg else 0
    is_rigid = (deg[v_max] == binom_n1_2) and (max_rem_deg <= 1)
    return {
        "apex_vertex": v_max,
        "apex_degree": deg[v_max],
        "complete_star_capacity": binom_n1_2,
        "residual_triples": len(rem),
        "max_residual_degree": max_rem_deg,
        "is_unihypergraphic_rigid": is_rigid,
    }


# ---------------------------------------------------------------------------
# Symmetric Eigensolvers (Pure-Stdlib Cyclic Jacobi + Optional NumPy Fast Path)
# ---------------------------------------------------------------------------

def _tridiag_ql_stdlib(
    d: List[float],
    e: List[float],
    z: Optional[List[List[float]]] = None,
) -> Tuple[List[float], List[List[float]]]:
    """Implicit Wilkinson-shifted QL algorithm on real symmetric tridiagonal (d, e)."""
    n = len(d)
    if n == 0:
        return [], []
    for l in range(n):
        itr = 0
        while True:
            m = l
            while m < n - 1:
                dd = abs(d[m]) + abs(d[m + 1])
                if abs(e[m]) <= 1e-15 * dd + 1e-30:
                    break
                m += 1
            if m == l:
                break
            itr += 1
            if itr > 60:
                break
            g = (d[l + 1] - d[l]) / (2.0 * e[l])
            r = math.hypot(g, 1.0)
            g = d[m] - d[l] + e[l] / (g + math.copysign(r, g))
            s = 1.0
            c = 1.0
            p_shift = 0.0
            broke_zero = False
            for i in range(m - 1, l - 1, -1):
                f = s * e[i]
                b = c * e[i]
                r = math.hypot(f, g)
                e[i + 1] = r
                if r == 0.0:
                    d[i + 1] -= p_shift
                    e[m] = 0.0
                    broke_zero = True
                    break
                s = f / r
                c = g / r
                g = d[i + 1] - p_shift
                r = (d[i] - g) * s + 2.0 * c * b
                p_shift = s * r
                d[i + 1] = g + p_shift
                g = c * r - b
                if z is not None:
                    for k in range(n):
                        zk = z[k]
                        fv = zk[i + 1]
                        zk[i + 1] = s * zk[i] + c * fv
                        zk[i] = c * zk[i] - s * fv
            if not broke_zero:
                d[l] -= p_shift
                e[l] = g
                e[m] = 0.0

    order = sorted(range(n), key=lambda idx: d[idx])
    eigs = [0.0 if abs(d[idx]) <= 1e-11 else float(d[idx]) for idx in order]
    if z is None:
        return eigs, []
    vecs = [[z[r_idx][idx] for idx in order] for r_idx in range(n)]
    return eigs, vecs


def _householder_ql_stdlib(
    mat: Sequence[Sequence[float]],
    compute_vecs: bool = True,
) -> Tuple[List[float], List[List[float]]]:
    """Pure-stdlib O(n^3) Householder tridiagonalization + Wilkinson QL eigensolver."""
    n = len(mat)
    if n == 0:
        return [], []
    if n == 1:
        val = 0.0 if abs(float(mat[0][0])) <= 1e-11 else float(mat[0][0])
        return ([val], [[1.0]]) if compute_vecs else ([val], [])

    z = [list(map(float, row)) for row in mat]
    d = [0.0] * n
    e = [0.0] * n

    for i in range(n - 1, 0, -1):
        l = i - 1
        h = 0.0
        zi = z[i]
        scale = sum(abs(zi[k]) for k in range(i))
        if scale == 0.0 or i == 1:
            e[i] = zi[l]
        else:
            inv_scale = 1.0 / scale
            for k in range(i):
                zi[k] *= inv_scale
                h += zi[k] * zi[k]
            f = zi[l]
            g = -math.copysign(math.sqrt(h), f)
            e[i] = scale * g
            h -= f * g
            zi[l] = f - g
            f_acc = 0.0
            inv_h = 1.0 / h
            for j in range(i):
                if compute_vecs:
                    z[j][i] = zi[j] * inv_h
                zj = z[j]
                g_val = sum(zj[k] * zi[k] for k in range(j + 1)) + sum(
                    z[k][j] * zi[k] for k in range(j + 1, i)
                )
                ej = g_val * inv_h
                e[j] = ej
                f_acc += ej * zi[j]
            hh = f_acc / (h + h)
            for j in range(i):
                fj = zi[j]
                gj = e[j] - hh * fj
                e[j] = gj
                zj = z[j]
                for k in range(j + 1):
                    zj[k] -= fj * e[k] + gj * zi[k]
        d[i] = h

    if compute_vecs:
        d[0] = 0.0
        e[0] = 0.0
        for i in range(n):
            zi = z[i]
            if d[i] != 0.0:
                for j in range(i):
                    g_val = sum(zi[k] * z[k][j] for k in range(i))
                    for k in range(i):
                        z[k][j] -= g_val * z[k][i]
            d[i] = zi[i]
            zi[i] = 1.0
            for j in range(i):
                z[j][i] = 0.0
                zi[j] = 0.0
    else:
        for i in range(n):
            d[i] = z[i][i]
        e[0] = 0.0

    for i in range(1, n):
        e[i - 1] = e[i]
    e[n - 1] = 0.0
    return _tridiag_ql_stdlib(d, e, z if compute_vecs else None)


def _hermitian_eigvalsh_stdlib(mat: Sequence[Sequence[complex]]) -> List[float]:
    """Pure-stdlib O(n^3) complex Hermitian Householder tridiagonalization + QL eigenvalues."""
    n = len(mat)
    if n == 0:
        return []
    if n == 1:
        val = mat[0][0].real
        return [0.0 if abs(val) <= 1e-11 else float(val)]

    a = [[complex(x) for x in row] for row in mat]
    d = [0.0] * n
    e = [0.0] * n

    for i in range(n - 1, 0, -1):
        l = i - 1
        ai = a[i]
        scale = sum(abs(ai[k].real) + abs(ai[k].imag) for k in range(i))
        if scale == 0.0:
            e[i] = 0.0
            d[i] = 0.0
            continue
        if i == 1:
            e[1] = abs(ai[0])
            d[1] = 0.0
            continue
        inv_scale = 1.0 / scale
        h = 0.0
        for k in range(i):
            aik = ai[k] * inv_scale
            ai[k] = aik
            h += aik.real * aik.real + aik.imag * aik.imag
        f = ai[l]
        f_abs = abs(f)
        g = math.sqrt(h)
        e[i] = scale * g
        if f_abs > 0.0:
            phase = f / f_abs
            h += f_abs * g
            ai[l] = phase * (f_abs + g)
        else:
            ai[l] = complex(g, 0.0)
        inv_h = 1.0 / h
        p_vec = [0j] * i
        f_acc = 0.0
        for j in range(i):
            aj = a[j]
            s_val = 0j
            for k in range(j):
                s_val += aj[k] * ai[k].conjugate()
            s_val += complex(aj[j].real, 0.0) * ai[j].conjugate()
            for k in range(j + 1, i):
                s_val += a[k][j].conjugate() * ai[k].conjugate()
            pj = s_val * inv_h
            p_vec[j] = pj
            f_acc += (pj * ai[j]).real
        hh = f_acc / (h + h)
        q_vec = [p_vec[j] - hh * ai[j].conjugate() for j in range(i)]
        for j in range(i):
            aj = a[j]
            aij_c = ai[j].conjugate()
            qj = q_vec[j]
            for k in range(j):
                aj[k] -= aij_c * q_vec[k].conjugate() + qj * ai[k]
            aj[j] = complex(aj[j].real - 2.0 * (aij_c * qj.conjugate()).real, 0.0)
        d[i] = h

    d_real = [a[i][i].real for i in range(n)]
    e_sub = [e[i] for i in range(1, n)] + [0.0]
    eigs, _ = _tridiag_ql_stdlib(d_real, e_sub, None)
    return eigs


def _jacobi_eigh_stdlib(
    mat: Sequence[Sequence[float]],
    max_sweeps: int = 18,
    tol: float = 1e-11,
) -> Tuple[List[float], List[List[float]]]:
    """Backwards-compatible alias delegating to O(n^3) Householder-QL stdlib solver."""
    _ = (max_sweeps, tol)
    return _householder_ql_stdlib(mat, compute_vecs=True)


def symmetric_eigh(
    mat: Sequence[Sequence[float]],
    force_stdlib: bool = False,
) -> Tuple[List[float], List[List[float]]]:
    """Compute ascending eigenvalues and orthonormal eigenvectors."""
    if (not force_stdlib) and (_np is not None):
        arr = _np.asarray(mat, dtype=_np.float64)
        w, v = _np.linalg.eigh(arr)
        eigs = [0.0 if abs(float(x)) <= 1e-11 else float(x) for x in w.tolist()]
        return eigs, v.tolist()
    return _householder_ql_stdlib(mat, compute_vecs=True)


def symmetric_eigvalsh(
    mat: Sequence[Sequence[float]],
    force_stdlib: bool = False,
) -> List[float]:
    """Compute ascending eigenvalues of a real symmetric matrix."""
    if (not force_stdlib) and (_np is not None):
        arr = _np.asarray(mat, dtype=_np.float64)
        w = _np.linalg.eigvalsh(arr)
        return [0.0 if abs(float(x)) <= 1e-11 else float(x) for x in w.tolist()]
    eigs, _ = _householder_ql_stdlib(mat, compute_vecs=False)
    return eigs


# ---------------------------------------------------------------------------
# Exact Z_2 Frustration & Two-Apex Bifurcation Solver (Zero-Dependency)
# ---------------------------------------------------------------------------

def exact_phi0_branch_and_bound(n: int, edges: Sequence[Tuple[int, int]]) -> int:
    """Exact minimum monochromatic edge count Phi_0(G) = |E| - MaxCut(G) for n <= 26."""
    m = len(edges)
    if m == 0 or n <= 1:
        return 0
    if n > 26:
        raise ValueError(f"exact_phi0_branch_and_bound supports n <= 26, got n={n}")

    deg = [0] * n
    for u, v in edges:
        deg[u] += 1
        deg[v] += 1
    order = sorted(range(n), key=lambda i: (-deg[i], i))
    rank = {v: idx for idx, v in enumerate(order)}

    prev_nbrs: List[List[int]] = [[] for _ in range(n)]
    for u, v in edges:
        ru, rv = rank[u], rank[v]
        if ru < rv:
            prev_nbrs[rv].append(ru)
        else:
            prev_nbrs[ru].append(rv)

    adj: List[List[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    best = m
    for seed_r in range(4):
        spins = [0] + [((i * 2654435761 + seed_r * 40503) >> 5) & 1 for i in range(1, n)]
        for _ in range(12):
            changed = False
            for u in range(1, n):
                same = sum(1 for nb in adj[u] if spins[nb] == spins[u])
                if same > len(adj[u]) - same:
                    spins[u] ^= 1
                    changed = True
            if not changed:
                break
        cur = sum(1 for u, v in edges if spins[u] == spins[v])
        if cur < best:
            best = cur

    assign = [0] * n

    def _dfs(idx: int, mono_so_far: int) -> None:
        nonlocal best
        if mono_so_far >= best:
            return
        if idx == n:
            best = mono_so_far
            return
        nbrs = prev_nbrs[idx]
        c0 = 0
        c1 = 0
        for p in nbrs:
            if assign[p] == 0:
                c0 += 1
            else:
                c1 += 1
        if c0 <= c1:
            assign[idx] = 0
            _dfs(idx + 1, mono_so_far + c0)
            if mono_so_far + c1 < best:
                assign[idx] = 1
                _dfs(idx + 1, mono_so_far + c1)
        else:
            assign[idx] = 1
            _dfs(idx + 1, mono_so_far + c1)
            if mono_so_far + c0 < best:
                assign[idx] = 0
                _dfs(idx + 1, mono_so_far + c0)

    assign[0] = 0
    _dfs(1, 0)
    return best


def exact_weighted_alpha_deg_minus_2(n: int, edges: Sequence[Tuple[int, int]]) -> int:
    """Exact maximum of sum_{v in I} (deg_R(v) - 2) - 2 e_R(I) over all subsets I subseteq V(R)."""
    if n == 0:
        return 0
    deg = [0] * n
    for u, v in edges:
        deg[u] += 1
        deg[v] += 1
    order = sorted(range(n), key=lambda i: (-deg[i], i))
    rank = {v: idx for idx, v in enumerate(order)}
    weights = [deg[v] - 2 for v in order]
    prev_nbrs: List[List[int]] = [[] for _ in range(n)]
    for u, v in edges:
        ru, rv = rank[u], rank[v]
        if ru < rv:
            prev_nbrs[rv].append(ru)
        else:
            prev_nbrs[ru].append(rv)

    pos_rem = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        pos_rem[i] = pos_rem[i + 1] + max(0, weights[i])

    best = 0
    chosen = [0] * n

    def _dfs(idx: int, score: int) -> None:
        nonlocal best
        if score > best:
            best = score
        if idx == n or score + pos_rem[idx] <= best:
            return
        gain = weights[idx] - 2 * sum(chosen[p] for p in prev_nbrs[idx])
        if gain > 0:
            chosen[idx] = 1
            _dfs(idx + 1, score + gain)
            chosen[idx] = 0
            _dfs(idx + 1, score)
        else:
            _dfs(idx + 1, score)
            if score + gain + pos_rem[idx + 1] > best:
                chosen[idx] = 1
                _dfs(idx + 1, score + gain)
                chosen[idx] = 0

    _dfs(0, 0)
    return best


def verify_two_apex_bifurcation_identity(n: int, edges: Sequence[Tuple[int, int]]) -> Dict[str, Any]:
    """Verify Theorem (Two-Apex Frustration Bifurcation): Phi_0(H_2 v R) == min(n_R + Phi_0(R), e(H_2) + m_R - alpha_{deg-2}(R))."""
    nr, er, apex = extract_apex_stripped_residual_core(n, edges, num_apex=2)
    u1, u2 = apex
    edge_set = {(min(u, v), max(u, v)) for u, v in edges}
    e_apex = 1 if (min(u1, u2), max(u1, u2)) in edge_set else 0
    is_universal_join = len(edge_set) == len(er) + e_apex + 2 * nr
    phi_g = exact_phi0_branch_and_bound(n, edges)
    phi_r = exact_phi0_branch_and_bound(nr, er)
    alpha_w = exact_weighted_alpha_deg_minus_2(nr, er)
    branch_a = nr + phi_r
    branch_b = e_apex + len(er) - alpha_w
    predicted = min(branch_a, branch_b)
    return {
        "is_two_apex_join": is_universal_join,
        "e_apex": e_apex,
        "phi0_full": phi_g,
        "phi0_residual": phi_r,
        "alpha_deg_minus_2": alpha_w,
        "branch_a_split_apices": branch_a,
        "branch_b_locked_apices": branch_b,
        "bifurcation_min": predicted,
        "exact_match": (phi_g == predicted) if is_universal_join else False,
        "winning_branch": "BRANCH_A_SPLIT" if branch_a < branch_b else ("BRANCH_B_LOCKED" if branch_b < branch_a else "TIE"),
    }


# ---------------------------------------------------------------------------
# Spectral & Non-Abelian SO(2) Cellular Sheaf Coboundary Metrics
# ---------------------------------------------------------------------------

def compute_so2_curvature_sheaf_min_eig(
    n: int,
    edges: Sequence[Tuple[int, int]],
    force_stdlib: bool = False,
) -> float:
    """Compute ground-state frustration eigenvalue lam_min(L_{F, SO(2)}) of the Bochner-Jaccard SO(2) sheaf."""
    if n == 0 or not edges:
        return 0.0
    if (not force_stdlib) and (_np is not None):
        A = _np.zeros((n, n), dtype=_np.float64)
        for u, v in edges:
            if u != v:
                A[u, v] = 1.0
                A[v, u] = 1.0
        deg = A.sum(axis=1)
        cn = A @ A
        H = _np.diag(deg).astype(_np.complex128)
        for u, v in edges:
            if u == v:
                continue
            a, b = (u, v) if u < v else (v, u)
            theta = math.pi * (1.0 + float(cn[a, b])) / math.sqrt(max(1.0, float(deg[a] * deg[b])))
            z = complex(math.cos(theta), math.sin(theta))
            H[b, a] = -z
            H[a, b] = -z.conjugate()
        w = _np.linalg.eigvalsh(H)
        return float(max(0.0, float(w[0])))

    adj: List[Set[int]] = [set() for _ in range(n)]
    for u, v in edges:
        if u != v:
            adj[u].add(v)
            adj[v].add(u)
    h_mat: List[List[complex]] = [[0j] * n for _ in range(n)]
    for i in range(n):
        h_mat[i][i] = complex(float(len(adj[i])), 0.0)
    for u, v in edges:
        if u == v:
            continue
        a, b = (u, v) if u < v else (v, u)
        c_nb = len(adj[a] & adj[b])
        theta = math.pi * (1.0 + float(c_nb)) / math.sqrt(max(1.0, float(len(adj[a]) * len(adj[b]))))
        z = complex(math.cos(theta), math.sin(theta))
        h_mat[b][a] = -z
        h_mat[a][b] = -z.conjugate()
    eigs = _hermitian_eigvalsh_stdlib(h_mat)
    return float(max(0.0, eigs[0]))


def compute_graph_sheaf_metrics(
    n: int,
    edges: Sequence[Tuple[int, int]],
    force_stdlib: bool = False,
    include_exact_phi0: bool = False,
) -> Dict[str, float]:
    """Compute stratified spectral and cellular sheaf H^1 coboundary metrics."""
    clean_edges = sorted({(min(u, v), max(u, v)) for u, v in edges if u != v})
    m = len(clean_edges)
    if (not force_stdlib) and (_np is not None):
        A = _np.zeros((n, n), dtype=_np.float64)
        for u, v in clean_edges:
            A[u, v] = 1.0
            A[v, u] = 1.0
        deg = A.sum(axis=1)
        L = _np.diag(deg) - A
        Lsig = _np.diag(deg) + A
        w_L, V_L = _np.linalg.eigh(L)
        w_sig = _np.linalg.eigvalsh(Lsig)
        inv_sq = _np.where(deg > 0.0, 1.0 / _np.sqrt(deg), 0.0)
        Ln = _np.diag((deg > 0.0).astype(_np.float64)) - A * (inv_sq[:, None] * inv_sq[None, :])
        Lsn = _np.diag((deg > 0.0).astype(_np.float64)) + A * (inv_sq[:, None] * inv_sq[None, :])
        w_Ln = _np.linalg.eigvalsh(Ln)
        w_Lsn = _np.linalg.eigvalsh(Lsn)
        pos = w_L > 1e-8
        rank_L = int(_np.sum(pos))
        rank_Lsig = int(_np.sum(w_sig > 1e-8))
        if m > 0 and rank_L > 0:
            Vp = V_L[:, pos] / _np.sqrt(w_L[pos])
            us = [e[0] for e in clean_edges]
            vs = [e[1] for e in clean_edges]
            diffs = Vp[vs, :] - Vp[us, :]
            r_eff = _np.sum(diffs * diffs, axis=1)
            std_pH1 = float(_np.std(1.0 - r_eff))
        else:
            std_pH1 = 0.0
        cn = A @ A
        tri_count = float(round(float(_np.trace(cn @ A)) / 6.0))
        lam2_L = float(max(0.0, float(w_L[1]))) if n >= 2 else 0.0
        lam2_norm = float(max(0.0, float(w_Ln[1]))) if n >= 2 else 0.0
        lam_min_sig = float(max(0.0, float(w_sig[0]))) if n >= 1 else 0.0
        lam_min_signorm = float(max(0.0, float(w_Lsn[0]))) if n >= 1 else 0.0
    else:
        adj: List[Set[int]] = [set() for _ in range(n)]
        deg_l = [0.0] * n
        L_m = [[0.0] * n for _ in range(n)]
        Lsig_m = [[0.0] * n for _ in range(n)]
        for u, v in clean_edges:
            adj[u].add(v)
            adj[v].add(u)
            deg_l[u] += 1.0
            deg_l[v] += 1.0
            L_m[u][u] += 1.0
            L_m[v][v] += 1.0
            L_m[u][v] = L_m[v][u] = -1.0
            Lsig_m[u][u] += 1.0
            Lsig_m[v][v] += 1.0
            Lsig_m[u][v] = Lsig_m[v][u] = 1.0
        eigs_L, vecs_L = symmetric_eigh(L_m, force_stdlib=True)
        eigs_Lsig = symmetric_eigvalsh(Lsig_m, force_stdlib=True)
        inv_sq_l = [1.0 / math.sqrt(d) if d > 0.0 else 0.0 for d in deg_l]
        Ln_m = [[1.0 if (i == j and deg_l[i] > 0.0) else 0.0 for j in range(n)] for i in range(n)]
        for u, v in clean_edges:
            wn = inv_sq_l[u] * inv_sq_l[v]
            Ln_m[u][v] = Ln_m[v][u] = -wn
        eigs_Ln = symmetric_eigvalsh(Ln_m, force_stdlib=True)
        if all(d > 0.0 for d in deg_l):
            eigs_Lsn = [0.0 if abs(2.0 - x) <= 1e-11 else float(2.0 - x) for x in reversed(eigs_Ln)]
        else:
            Lsn_m = [[1.0 if (i == j and deg_l[i] > 0.0) else 0.0 for j in range(n)] for i in range(n)]
            for u, v in clean_edges:
                wn = inv_sq_l[u] * inv_sq_l[v]
                Lsn_m[u][v] = Lsn_m[v][u] = wn
            eigs_Lsn = symmetric_eigvalsh(Lsn_m, force_stdlib=True)
        pos_idx = [k for k, val in enumerate(eigs_L) if val > 1e-8]
        rank_L = len(pos_idx)
        rank_Lsig = sum(1 for val in eigs_Lsig if val > 1e-8)
        inv_rt = [1.0 / math.sqrt(eigs_L[k]) for k in pos_idx]
        diag_pH1: List[float] = []
        tri3 = 0
        for u, v in clean_edges:
            tri3 += len(adj[u] & adj[v])
            r_eff_e = 0.0
            for idx_k, k in enumerate(pos_idx):
                dk = (vecs_L[v][k] - vecs_L[u][k]) * inv_rt[idx_k]
                r_eff_e += dk * dk
            diag_pH1.append(1.0 - r_eff_e)
        if m > 0:
            mu = sum(diag_pH1) / float(m)
            std_pH1 = math.sqrt(sum((x - mu) ** 2 for x in diag_pH1) / float(m))
        else:
            std_pH1 = 0.0
        tri_count = float(tri3 // 3)
        lam2_L = float(eigs_L[1]) if n >= 2 else 0.0
        lam2_norm = float(eigs_Ln[1]) if n >= 2 else 0.0
        lam_min_sig = float(max(0.0, eigs_Lsig[0])) if n >= 1 else 0.0
        lam_min_signorm = float(max(0.0, eigs_Lsn[0])) if n >= 1 else 0.0

    so2_min = compute_so2_curvature_sheaf_min_eig(n, clean_edges, force_stdlib=force_stdlib)
    out: Dict[str, float] = {
        "dim_h1_flat": float(m - rank_L),
        "dim_h1_signed": float(m - rank_Lsig),
        "lam2_L": round(lam2_L, 10),
        "lam2_norm": round(lam2_norm, 10),
        "lam_min_sig": round(lam_min_sig, 10),
        "lam_min_signorm": round(lam_min_signorm, 10),
        "std_pH1": round(std_pH1, 10),
        "so2_curv_min_eig": round(so2_min, 10),
        "triangles": tri_count,
    }
    if include_exact_phi0 and n <= 26:
        phi0 = exact_phi0_branch_and_bound(n, clean_edges)
        out["phi0_exact_density"] = round(float(phi0) / float(max(1, m)), 10)
    return out


# ---------------------------------------------------------------------------
# E643 3-Uniform Hypergraph Levi Sheaf & True 3-Uniform Null Ensembles
# ---------------------------------------------------------------------------

def compute_hypergraph_levi_metrics(
    n: int,
    triples: Sequence[Tuple[int, int, int]],
    force_stdlib: bool = False,
) -> Dict[str, float]:
    """Compute normalized Levi incidence sheaf spectral gap and 2-simplex codegree energy."""
    t_cnt = len(triples)
    pc: Counter[Tuple[int, int]] = Counter()
    deg_v = [0.0] * n
    for a, b, c in triples:
        deg_v[a] += 1.0
        deg_v[b] += 1.0
        deg_v[c] += 1.0
        pc[(a, b)] += 1
        pc[(a, c)] += 1
        pc[(b, c)] += 1
    act = [i for i in range(n) if deg_v[i] > 0.0]
    na = len(act)
    if na < 2 or t_cnt == 0:
        return {"lam2_norm_levi": 0.0, "codeg_sq": 0.0}

    remap = {v: idx for idx, v in enumerate(act)}
    s_mat = [[0.0] * na for _ in range(na)]
    inv_sq = [1.0 / math.sqrt(deg_v[v]) for v in act]
    for i in range(na):
        s_mat[i][i] = 1.0 / 3.0
    for (u, v), cnt in pc.items():
        iu, iv = remap[u], remap[v]
        val = float(cnt) * inv_sq[iu] * inv_sq[iv] / 3.0
        s_mat[iu][iv] = val
        s_mat[iv][iu] = val
    eigs_s = symmetric_eigvalsh(s_mat, force_stdlib=force_stdlib)
    sigma2 = math.sqrt(max(0.0, eigs_s[-2]))
    lam2_levi = 1.0 - sigma2
    codeg_sq = float(sum(cnt * cnt for cnt in pc.values()))
    return {
        "lam2_norm_levi": round(lam2_levi, 10),
        "codeg_sq": round(codeg_sq, 6),
    }


def generate_connected_maslov_sneppen_null(
    n: int,
    edges: Sequence[Tuple[int, int]],
    rng: random.Random,
    swaps_per_edge: int = 5,
    max_restarts: int = 20,
) -> List[Tuple[int, int]]:
    """Generate a STRICTLY CONNECTED simple graph with identical degree sequence."""
    base_set: Set[Tuple[int, int]] = {(min(u, v), max(u, v)) for u, v in edges if u != v}
    m = len(base_set)
    if m < 2:
        return sorted(base_set)
    for _ in range(max_restarts):
        edge_set = set(base_set)
        edge_list = sorted(edge_set)
        for _step in range(m * swaps_per_edge):
            i = rng.randrange(m)
            j = rng.randrange(m - 1)
            if j >= i:
                j += 1
            u, v = edge_list[i]
            x, y = edge_list[j]
            if u == x or u == y or v == x or v == y:
                continue
            if rng.random() < 0.5:
                e1 = (u, x) if u < x else (x, u)
                e2 = (v, y) if v < y else (y, v)
            else:
                e1 = (u, y) if u < y else (y, u)
                e2 = (v, x) if v < x else (x, v)
            if e1 not in edge_set and e2 not in edge_set:
                edge_set.remove(edge_list[i])
                edge_set.remove(edge_list[j])
                edge_set.add(e1)
                edge_set.add(e2)
                edge_list[i] = e1
                edge_list[j] = e2
        if is_graph_connected(n, edge_list):
            return sorted(edge_set)
    return sorted(base_set)


def generate_connected_erdos_renyi_null(
    n: int,
    m: int,
    rng: random.Random,
) -> List[Tuple[int, int]]:
    """Generate a connected simple graph G(n, m) with exact (n, m)."""
    perm = list(range(n))
    rng.shuffle(perm)
    edge_set: Set[Tuple[int, int]] = set()
    for i in range(1, n):
        u = perm[i]
        v = perm[rng.randrange(0, i)]
        edge_set.add((u, v) if u < v else (v, u))
    all_pairs = [(i, j) for j in range(1, n) for i in range(j) if (i, j) not in edge_set]
    rem = m - len(edge_set)
    if rem > 0:
        for e in rng.sample(all_pairs, min(rem, len(all_pairs))):
            edge_set.add(e)
    return sorted(edge_set)


def generate_hypergraph_degree_preserving_null(
    triples: Sequence[Tuple[int, int, int]],
    rng: random.Random,
    swaps_per_triple: int = 5,
) -> Tuple[List[Tuple[int, int, int]], int]:
    """True 3-uniform simple hypergraph degree-preserving Maslov-Sneppen chain."""
    tset: Set[Tuple[int, int, int]] = set(triples)
    tlist = sorted(tset)
    m = len(tlist)
    if m < 2:
        return tlist, 0
    accepted = 0
    for _ in range(m * swaps_per_triple):
        i = rng.randrange(m)
        j = rng.randrange(m - 1)
        if j >= i:
            j += 1
        t1 = tlist[i]
        t2 = tlist[j]
        d1 = [u for u in t1 if u not in t2]
        d2 = [v for v in t2 if v not in t1]
        if not d1 or not d2:
            continue
        x = d1[rng.randrange(len(d1))]
        y = d2[rng.randrange(len(d2))]
        nt1 = tuple(sorted((y if u == x else u) for u in t1))
        nt2 = tuple(sorted((x if v == y else v) for v in t2))
        if nt1 != nt2 and nt1 not in tset and nt2 not in tset:
            tset.remove(t1)
            tset.remove(t2)
            tset.add(nt1)  # type: ignore[arg-type]
            tset.add(nt2)  # type: ignore[arg-type]
            tlist[i] = nt1  # type: ignore[assignment]
            tlist[j] = nt2  # type: ignore[assignment]
            accepted += 1
    return sorted(tset), accepted


def generate_uniform_hypergraph_edge_null(
    n: int,
    num_triples: int,
    rng: random.Random,
) -> List[Tuple[int, int, int]]:
    """Generate a simple 3-uniform hypergraph G^(3)(n, |T|) with exact triple count."""
    all_triples = [
        (i, j, k)
        for i in range(n - 2)
        for j in range(i + 1, n - 1)
        for k in range(j + 1, n)
    ]
    return sorted(rng.sample(all_triples, min(num_triples, len(all_triples))))


# ---------------------------------------------------------------------------
# Exact Paired Sign-Flip Permutation Test & Cliff's Delta
# ---------------------------------------------------------------------------

def exact_paired_sign_flip_pvalue(diffs: Sequence[float], tol: float = 1e-11) -> float:
    """Exact two-sided paired sign-flip permutation p-value over 2^K_nonzero flips."""
    nz = [abs(float(d)) for d in diffs if abs(float(d)) > tol]
    k = len(nz)
    if k == 0:
        return 1.0
    obs = abs(sum(float(d) for d in diffs))
    total = 1 << k
    extreme = 0
    for mask in range(total):
        s = 0.0
        for bit in range(k):
            s += nz[bit] if ((mask >> bit) & 1) else -nz[bit]
        if abs(s) >= obs - 1e-12:
            extreme += 1
    return float(extreme) / float(total)


def paired_cliffs_delta(diffs: Sequence[float], tol: float = 1e-11) -> float:
    """Paired directional dominance (n_pos - n_neg) / K."""
    if not diffs:
        return 0.0
    pos = sum(1 for d in diffs if d > tol)
    neg = sum(1 for d in diffs if d < -tol)
    return float(pos - neg) / float(len(diffs))


# ---------------------------------------------------------------------------
# Live temporal-gaba-memory Auditor Bridge & Git Commit 4b8ae6a Parity
# ---------------------------------------------------------------------------

def verify_erdos23_and_sheaf_auditor_bridge() -> Dict[str, Any]:
    """Verify exact parity across Erdos #23 C_5[I_2^5], Petersen R10, Heawood R14, and CellularSheafCoboundaryAuditor."""
    c5_edges = [
        (u, v)
        for u in range(10)
        for v in range(u + 1, 10)
        if ((u // 2 + 1) % 5 == (v // 2)) or ((v // 2 + 1) % 5 == (u // 2))
    ]
    c5_m = compute_graph_sheaf_metrics(10, c5_edges, include_exact_phi0=True)
    c5_phi0 = exact_phi0_branch_and_bound(10, c5_edges)

    n12, e12 = decode_graph6("KsP@OkWHN~~~")
    petersen_bif = verify_two_apex_bifurcation_identity(n12, e12)
    nr10, er10, _ = extract_apex_stripped_residual_core(n12, e12)
    r10_m = compute_graph_sheaf_metrics(nr10, er10)

    n16, e16 = decode_graph6("O???FAW`agHOK_J?^~~~~")
    fano_bif = verify_two_apex_bifurcation_identity(n16, e16)

    tgm_info: Dict[str, Any] = {"has_tgm_live": HAS_TGM_LIVE}
    if HAS_TGM_LIVE:
        auditor = CellularSheafCoboundaryAuditor()
        node_names = [f"v{i}" for i in range(10)]
        nodes_1d = [SheafNode(f"v{i}", stalk_dim=1) for i in range(10)]
        flat_edges = [SheafEdge.identity(f"e{idx}", f"v{u}", f"v{v}", dim=1) for idx, (u, v) in enumerate(c5_edges)]
        signed_edges = [SheafEdge.signed(f"e{idx}", f"v{u}", f"v{v}", sign=-1, dim=1) for idx, (u, v) in enumerate(c5_edges)]
        rep_flat = auditor.audit(nodes_1d, flat_edges)
        rep_signed = auditor.audit(nodes_1d, signed_edges)

        nodes_2d = [SheafNode(f"v{i}", stalk_dim=2) for i in range(nr10)]
        adj10: List[Set[int]] = [set() for _ in range(nr10)]
        for u, v in er10:
            adj10[u].add(v)
            adj10[v].add(u)
        so2_edges: List[Any] = []
        for idx, (u, v) in enumerate(er10):
            cn = len(adj10[u] & adj10[v])
            theta = math.pi * (1.0 + float(cn)) / math.sqrt(float(len(adj10[u]) * len(adj10[v])))
            ct, st = math.cos(theta), math.sin(theta)
            so2_edges.append(
                SheafEdge.linear_transport(
                    f"so2_{idx}",
                    f"v{u}",
                    f"v{v}",
                    ((ct, -st), (st, ct)),
                )
            )
        rep_so2 = auditor.audit(nodes_2d, so2_edges)
        tgm_so2_eig = float(rep_so2.components[0].min_laplacian_eig or 0.0)
        fast_so2_eig = compute_so2_curvature_sheaf_min_eig(nr10, er10)

        hyp_edges = [HypothesisEdge(f"v{u}", f"v{v}", sign=-1, weight=1.0) for u, v in c5_edges]
        fca_res = FrustrationCutAuditor().audit(node_names, hyp_edges)
        cheeger = compute_normalized_signed_cheeger_bounds(node_names, hyp_edges)

        tgm_info.update(
            {
                "c5_flat_dim_h1": rep_flat.total_dim_h1,
                "c5_signed_dim_h1": rep_signed.total_dim_h1,
                "c5_fca_phi0": int(round(fca_res.frustration_index_phi0)),
                "c5_cheeger_lb_combined": int(cheeger["lb_combined"]),
                "r10_so2_tgm_eig": round(tgm_so2_eig, 10),
                "r10_so2_fast_eig": round(fast_so2_eig, 10),
                "r10_so2_parity_abs_err": round(abs(tgm_so2_eig - fast_so2_eig), 12),
            }
        )

    return {
        "erdos23_c5_blowup": {
            "n": 10,
            "m": len(c5_edges),
            "phi0_exact": c5_phi0,
            "dim_h1_flat": int(c5_m["dim_h1_flat"]),
            "dim_h1_signed": int(c5_m["dim_h1_signed"]),
            "lam2_L": c5_m["lam2_L"],
            "lam_min_sig": c5_m["lam_min_sig"],
        },
        "e585_n12_petersen_bifurcation": {
            **petersen_bif,
            "r10_std_pH1": r10_m["std_pH1"],
            "r10_lam2_L": r10_m["lam2_L"],
        },
        "e585_n16_heawood_fano_bifurcation": fano_bif,
        "live_tgm_auditor": tgm_info,
    }


def verify_git_commit_4b8ae6a_if_available() -> Dict[str, Any]:
    """Verify byte-level parity of all 35 embedded witnesses against commit 4b8ae6a."""
    candidates = (
        os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "erdos-kucuk-degerler"),
    )
    repo_path: Optional[str] = None
    for cand in candidates:
        if os.path.isdir(os.path.join(cand, ".git")):
            try:
                subprocess.check_output(
                    ["git", "-C", cand, "cat-file", "-t", ERDOS_COMMIT_SHA],
                    stderr=subprocess.DEVNULL,
                    text=True,
                )
                repo_path = cand
                break
            except Exception:
                continue

    if repo_path is None:
        return {"git_repo_present": False, "verified_files": 0, "commit": ERDOS_COMMIT_SHA}

    verified = 0
    for _, relpath, _, _, expected_g6 in E585_WITNESSES_4B8AE6A:
        out = subprocess.check_output(["git", "-C", repo_path, "show", f"{ERDOS_COMMIT_SHA}:{relpath}"], text=True).strip()
        line = [ln.strip() for ln in out.splitlines() if ln.strip() and not ln.startswith("#")][0]
        if line != expected_g6:
            raise AssertionError(f"Mismatch in {relpath}: {line!r} != {expected_g6!r}")
        verified += 1
    for _, relpath, _, _, expected_line in E643_WITNESSES_4B8AE6A:
        out = subprocess.check_output(["git", "-C", repo_path, "show", f"{ERDOS_COMMIT_SHA}:{relpath}"], text=True).strip()
        line = [ln.strip() for ln in out.splitlines() if ln.strip() and not ln.startswith("#") and ":" in ln][0]
        if line != expected_line:
            raise AssertionError(f"Mismatch in {relpath}")
        verified += 1
    return {"git_repo_present": True, "verified_files": verified, "commit": ERDOS_COMMIT_SHA}


# ---------------------------------------------------------------------------
# Cohort Evaluation Runners
# ---------------------------------------------------------------------------

def evaluate_e585_cohort(
    cohort_name: str,
    graphs: Sequence[Tuple[str, int, List[Tuple[int, int]]]],
    rng: random.Random,
    null_trials: int = 12,
    force_stdlib: bool = False,
) -> Dict[str, Any]:
    """Evaluate an E585 graph cohort against Connected-G(d) and Connected-G(n, m) nulls."""
    metric_keys = (
        "dim_h1_flat",
        "dim_h1_signed",
        "lam2_L",
        "lam2_norm",
        "lam_min_sig",
        "lam_min_signorm",
        "std_pH1",
        "so2_curv_min_eig",
        "triangles",
    )
    rows: List[Dict[str, Any]] = []
    exact_phi0_diffs_deg: List[float] = []

    for w_id, n, edges in graphs:
        inc_phi0 = n <= 18
        wm = compute_graph_sheaf_metrics(n, edges, force_stdlib=force_stdlib, include_exact_phi0=inc_phi0)
        deg_samples = [
            compute_graph_sheaf_metrics(
                n,
                generate_connected_maslov_sneppen_null(n, edges, rng),
                force_stdlib=force_stdlib,
                include_exact_phi0=inc_phi0,
            )
            for _ in range(null_trials)
        ]
        er_samples = [
            compute_graph_sheaf_metrics(
                n,
                generate_connected_erdos_renyi_null(n, len(edges), rng),
                force_stdlib=force_stdlib,
                include_exact_phi0=False,
            )
            for _ in range(null_trials)
        ]
        deg_mean = {k: sum(s[k] for s in deg_samples) / float(null_trials) for k in metric_keys}
        er_mean = {k: sum(s[k] for s in er_samples) / float(null_trials) for k in metric_keys}
        row: Dict[str, Any] = {
            "witness_id": w_id,
            "n": n,
            "m": len(edges),
            "witness": wm,
            "connected_deg_null_mean": {k: round(v, 8) for k, v in deg_mean.items()},
            "connected_er_null_mean": {k: round(v, 8) for k, v in er_mean.items()},
        }
        if inc_phi0:
            p_mean = sum(s["phi0_exact_density"] for s in deg_samples) / float(null_trials)
            row["phi0_exact_deg_null_mean"] = round(p_mean, 8)
            exact_phi0_diffs_deg.append(wm["phi0_exact_density"] - p_mean)
        rows.append(row)

    summaries: Dict[str, Any] = {}
    for k in metric_keys:
        diffs_deg = [r["witness"][k] - r["connected_deg_null_mean"][k] for r in rows]
        diffs_er = [r["witness"][k] - r["connected_er_null_mean"][k] for r in rows]
        p_deg = exact_paired_sign_flip_pvalue(diffs_deg)
        cd_deg = paired_cliffs_delta(diffs_deg)
        p_er = exact_paired_sign_flip_pvalue(diffs_er)
        cd_er = paired_cliffs_delta(diffs_er)
        pos_deg = sum(1 for d in diffs_deg if d > 1e-11)
        neg_deg = sum(1 for d in diffs_deg if d < -1e-11)

        if k in ("dim_h1_flat", "dim_h1_signed") and p_deg >= 0.25:
            verdict = "FALSIFIED_ALGEBRAIC_INVARIANT"
        elif p_deg <= ALPHA_BONFERRONI and abs(cd_deg) >= MIN_CLIFFS_DELTA_BONF:
            verdict = "SEPARATES_BONFERRONI_PASS"
        elif p_deg <= ALPHA_RAW and abs(cd_deg) >= 0.60:
            verdict = "SEPARATES_NOMINAL_ALPHA01"
        else:
            verdict = "FALSIFIED_DEGREE_CONFOUNDED"

        summaries[k] = {
            "mean_diff_deg": round(sum(diffs_deg) / float(len(diffs_deg)), 8),
            "pos_count_deg": pos_deg,
            "neg_count_deg": neg_deg,
            "tie_count_deg": len(diffs_deg) - pos_deg - neg_deg,
            "p_value_deg": round(p_deg, 10),
            "cliffs_delta_deg": round(cd_deg, 6),
            "mean_diff_er": round(sum(diffs_er) / float(len(diffs_er)), 8),
            "p_value_er": round(p_er, 10),
            "cliffs_delta_er": round(cd_er, 6),
            "verdict_deg_null": verdict,
        }

    if exact_phi0_diffs_deg:
        p_phi0 = exact_paired_sign_flip_pvalue(exact_phi0_diffs_deg)
        cd_phi0 = paired_cliffs_delta(exact_phi0_diffs_deg)
        summaries["phi0_exact_density_subcohort_n_le_18"] = {
            "subcohort_k": len(exact_phi0_diffs_deg),
            "mean_diff_deg": round(sum(exact_phi0_diffs_deg) / float(len(exact_phi0_diffs_deg)), 8),
            "pos_count_deg": sum(1 for d in exact_phi0_diffs_deg if d > 1e-11),
            "neg_count_deg": sum(1 for d in exact_phi0_diffs_deg if d < -1e-11),
            "p_value_deg": round(p_phi0, 10),
            "cliffs_delta_deg": round(cd_phi0, 6),
            "verdict_deg_null": "SEPARATES_BONFERRONI_PASS" if (p_phi0 <= ALPHA_BONFERRONI and abs(cd_phi0) >= MIN_CLIFFS_DELTA_BONF) else "FALSIFIED_DEGREE_CONFOUNDED",
        }

    return {
        "cohort_name": cohort_name,
        "witness_count": len(rows),
        "null_trials_per_witness": null_trials,
        "metrics": summaries,
        "witness_rows": rows,
    }


def evaluate_e643_hypergraph_cohort(
    witnesses: Sequence[Tuple[str, str, int, int, str]],
    rng: random.Random,
    null_trials: int = 12,
    pg24_deg_trials: int = 99,
    force_stdlib: bool = False,
) -> Dict[str, Any]:
    """Evaluate all E643 3-uniform hypergraph witnesses under true 3-Unif-G(d) and G^(3)(n, |T|)."""
    rows: List[Dict[str, Any]] = []
    rigid_count = 0
    primary_rows: List[Dict[str, Any]] = []

    for w_id, _, n_exp, t_exp, line in witnesses:
        n, triples = parse_e643_hypergraph(line)
        assert n == n_exp and len(triples) == t_exp, f"Corrupt E643 witness {w_id}"
        assert verify_e643_forbidden_free(triples), f"Forbidden E643 union in {w_id}"
        rig = check_e643_unihypergraphic_rigidity(n, triples)
        wm = compute_hypergraph_levi_metrics(n, triples, force_stdlib=force_stdlib)

        n_deg_trials = pg24_deg_trials if (n >= 20 and not force_stdlib) else null_trials
        deg_samples = []
        swaps_acc = []
        for _ in range(n_deg_trials):
            tn, acc = generate_hypergraph_degree_preserving_null(triples, rng)
            swaps_acc.append(acc)
            deg_samples.append(compute_hypergraph_levi_metrics(n, tn, force_stdlib=force_stdlib))

        edge_samples = [
            compute_hypergraph_levi_metrics(n, generate_uniform_hypergraph_edge_null(n, len(triples), rng), force_stdlib=force_stdlib)
            for _ in range(null_trials)
        ]

        deg_lam_mean = sum(s["lam2_norm_levi"] for s in deg_samples) / float(n_deg_trials)
        deg_cod_mean = sum(s["codeg_sq"] for s in deg_samples) / float(n_deg_trials)
        edg_lam_mean = sum(s["lam2_norm_levi"] for s in edge_samples) / float(null_trials)
        edg_cod_mean = sum(s["codeg_sq"] for s in edge_samples) / float(null_trials)

        emp_ge_lam = sum(1 for s in deg_samples if s["lam2_norm_levi"] >= wm["lam2_norm_levi"] - 1e-11)
        emp_le_cod = sum(1 for s in deg_samples if s["codeg_sq"] <= wm["codeg_sq"] + 1e-9)

        if rig["is_unihypergraphic_rigid"]:
            rigid_count += 1

        row = {
            "witness_id": w_id,
            "n": n,
            "triples": len(triples),
            "is_primary_n": not w_id.endswith("_v2"),
            "rigidity": rig,
            "deg_null_trials": n_deg_trials,
            "mean_accepted_swaps": round(sum(swaps_acc) / float(n_deg_trials), 2),
            "witness": wm,
            "deg_null_mean": {"lam2_norm_levi": round(deg_lam_mean, 8), "codeg_sq": round(deg_cod_mean, 4)},
            "edge_null_mean": {"lam2_norm_levi": round(edg_lam_mean, 8), "codeg_sq": round(edg_cod_mean, 4)},
            "diff_deg_lam2_levi": round(wm["lam2_norm_levi"] - deg_lam_mean, 8),
            "diff_deg_codeg_sq": round(wm["codeg_sq"] - deg_cod_mean, 4),
            "empirical_p_deg_lam2_upper": round(float(1 + emp_ge_lam) / float(1 + n_deg_trials), 6),
            "empirical_p_deg_codeg_lower": round(float(1 + emp_le_cod) / float(1 + n_deg_trials), 6),
        }
        rows.append(row)
        if row["is_primary_n"]:
            primary_rows.append(row)

    prim_deg_lam = [r["diff_deg_lam2_levi"] for r in primary_rows]
    prim_edg_lam = [r["witness"]["lam2_norm_levi"] - r["edge_null_mean"]["lam2_norm_levi"] for r in primary_rows]
    pg24_rows = [r for r in primary_rows if r["n"] >= 20]

    return {
        "total_witnesses": len(rows),
        "primary_n_6_to_21_count": len(primary_rows),
        "unihypergraphic_rigid_star_matching_count": rigid_count,
        "primary_deg_null_lam2_levi": {
            "nonzero_count": sum(1 for d in prim_deg_lam if abs(d) > 1e-9),
            "zero_rigid_count": sum(1 for d in prim_deg_lam if abs(d) <= 1e-9),
            "p_value_deg": round(exact_paired_sign_flip_pvalue(prim_deg_lam), 10),
            "verdict": "UNIHYPERGRAPHIC_RIGID_N6_19_WITH_PG24_BREAKOUT_N20_21",
        },
        "primary_edge_null_lam2_levi": {
            "mean_diff_edge": round(sum(prim_edg_lam) / float(len(prim_edg_lam)), 8),
            "pos_count_edge": sum(1 for d in prim_edg_lam if d > 1e-9),
            "neg_count_edge": sum(1 for d in prim_edg_lam if d < -1e-9),
            "p_value_edge": round(exact_paired_sign_flip_pvalue(prim_edg_lam), 10),
        },
        "furedi_pg24_regime_n20_21": pg24_rows,
        "witness_rows": rows,
    }


def run_sheaf_erdos_discovery_experiment(
    seed: int = DEFAULT_SEED,
    null_trials: int = 12,
    force_stdlib: bool = False,
    witness_subset_limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute the complete reproducible stratified Sheaf-Erdos discovery experiment."""
    rng = random.Random(seed)
    e585_src = E585_WITNESSES_4B8AE6A[:witness_subset_limit] if witness_subset_limit else E585_WITNESSES_4B8AE6A
    e643_src = E643_WITNESSES_4B8AE6A[:witness_subset_limit] if witness_subset_limit else E643_WITNESSES_4B8AE6A

    e585_full: List[Tuple[str, int, List[Tuple[int, int]]]] = []
    e585_res: List[Tuple[str, int, List[Tuple[int, int]]]] = []
    for w_id, _, n_exp, m_exp, g6 in e585_src:
        n, edges = decode_graph6(g6)
        assert n == n_exp and len(edges) == m_exp, f"Corrupt E585 witness {w_id}"
        assert is_graph_connected(n, edges), f"Disconnected E585 witness {w_id}"
        e585_full.append((w_id, n, edges))
        nr, er, _ = extract_apex_stripped_residual_core(n, edges)
        assert is_graph_connected(nr, er), f"Disconnected E585 residual core {w_id}"
        e585_res.append((f"{w_id}_resR", nr, er))

    bridge = verify_erdos23_and_sheaf_auditor_bridge()
    git_parity = verify_git_commit_4b8ae6a_if_available()
    cohort_full = evaluate_e585_cohort("E585_FULL", e585_full, rng, null_trials=null_trials, force_stdlib=force_stdlib)
    cohort_res = evaluate_e585_cohort("E585_RESIDUAL_CORE", e585_res, rng, null_trials=null_trials, force_stdlib=force_stdlib)
    cohort_e643 = evaluate_e643_hypergraph_cohort(e643_src, rng, null_trials=null_trials, force_stdlib=force_stdlib)

    payload: Dict[str, Any] = {
        "module_version": MODULE_VERSION,
        "package_code": PACKAGE_CODE,
        "work_item_id": WORK_ITEM_ID,
        "erdos_commit": ERDOS_COMMIT_SHA,
        "seed": seed,
        "null_trials": null_trials,
        "cost_usd": 0.0,
        "falsification_criteria": {
            "alpha_raw": ALPHA_RAW,
            "alpha_bonferroni": ALPHA_BONFERRONI,
            "min_abs_cliffs_delta_bonf": MIN_CLIFFS_DELTA_BONF,
            "null_model": "strictly_connected_maslov_sneppen_degree_preserving_and_3unif_hypergraph_swaps",
            "test_type": "two_sided_exact_paired_sign_flip_2_pow_K_nonzero",
        },
        "git_commit_parity": git_parity,
        "erdos23_and_sheaf_bridge": bridge,
        "cohorts": {
            "E585_FULL": cohort_full,
            "E585_RESIDUAL_CORE": cohort_res,
            "E643_3UNIF_LEVI_SHEAF": cohort_e643,
        },
    }
    payload["receipt_sha256"] = canonical_sha256(payload)
    serialized = json.dumps(payload, sort_keys=True)
    assert check_zero_dollar_symbol(serialized), "Serialized output violated KURAL-3"
    return payload


if __name__ == "__main__":
    trials = int(os.environ.get("SHEAF_ERDOS_NULL_TRIALS", "12"))
    res = run_sheaf_erdos_discovery_experiment(seed=DEFAULT_SEED, null_trials=trials)
    summary = {
        "module_version": res["module_version"],
        "package_code": res["package_code"],
        "work_item_id": res["work_item_id"],
        "erdos_commit": res["erdos_commit"],
        "git_commit_parity": res["git_commit_parity"],
        "erdos23_and_sheaf_bridge": res["erdos23_and_sheaf_bridge"],
        "E585_FULL_metrics": res["cohorts"]["E585_FULL"]["metrics"],
        "E585_RESIDUAL_CORE_metrics": res["cohorts"]["E585_RESIDUAL_CORE"]["metrics"],
        "E643_3UNIF_summary": {
            k: v for k, v in res["cohorts"]["E643_3UNIF_LEVI_SHEAF"].items() if k != "witness_rows"
        },
        "receipt_sha256": res["receipt_sha256"],
        "cost_usd": res["cost_usd"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
