"""Next-generation cognitive-core architectures and falsification suite."""

from src.torch_hirpa.cognitive_core.config import (
    CognitiveCoreConfig,
    hirpa_v2_full_config,
    local_probe_config,
    path_b_dn_8x4_config,
    path_b_dn_12x3_config,
    path_b_swa_16x2_config,
    path_b_unshared_32l_config,
    sn_hirpa_full_config,
)
from src.torch_hirpa.cognitive_core.eggroll import EggrollConfig, eggroll_es_step
from src.torch_hirpa.cognitive_core.frontend import (
    SPECIAL_TOKENS,
    BytePatchEncoder,
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
)
from src.torch_hirpa.cognitive_core.hirpa_v2 import HIRPAv2
from src.torch_hirpa.cognitive_core.hnet import (
    HNetHIRPA,
    compute_atdc_ratio_loss,
    parallel_causal_ema,
)
from src.torch_hirpa.cognitive_core.hybrid_core import HybridCognitiveCore
from src.torch_hirpa.cognitive_core.resonance import (
    BeliefResonanceFortress,
    ResonanceHIRPA,
)
from src.torch_hirpa.cognitive_core.self_play import (
    AdaptiveProposerState,
    self_play_step,
)
from src.torch_hirpa.cognitive_core.azr_loop import (
    AZRCycleReport,
    AZROrbitConfig,
    AZROrbitState,
    run_azr_cycle,
)
from src.torch_hirpa.cognitive_core.checkpoint import (
    load_cognitive_checkpoint,
    save_cognitive_checkpoint,
    upload_checkpoint_to_hf,
)
from src.torch_hirpa.cognitive_core.sn_hirpa import SurprisalNativeHIRPA
from src.torch_hirpa.cognitive_core.zero_trust import ZeroTrustDualDoorHIRPA

__all__ = [
    "AZRCycleReport",
    "AZROrbitConfig",
    "AZROrbitState",
    "AdaptiveProposerState",
    "BeliefResonanceFortress",
    "BytePatchEncoder",
    "CognitiveCoreConfig",
    "EggrollConfig",
    "HIRPAv2",
    "HNetHIRPA",
    "HybridCognitiveCore",
    "ProtectedByteSubwordTokenizer",
    "ResonanceHIRPA",
    "RoleTokenIDs",
    "SPECIAL_TOKENS",
    "SurprisalNativeHIRPA",
    "ZeroTrustDualDoorHIRPA",
    "compute_atdc_ratio_loss",
    "eggroll_es_step",
    "hirpa_v2_full_config",
    "load_cognitive_checkpoint",
    "local_probe_config",
    "parallel_causal_ema",
    "path_b_dn_8x4_config",
    "path_b_dn_12x3_config",
    "path_b_swa_16x2_config",
    "path_b_unshared_32l_config",
    "run_azr_cycle",
    "save_cognitive_checkpoint",
    "self_play_step",
    "sn_hirpa_full_config",
    "upload_checkpoint_to_hf",
]
