"""
File to import matchers. The module's import are within the functions, so that
a module is imported only if needed, reducing the number of raised errors and
warnings due to unused modules.
"""

from importlib.metadata import version, PackageNotFoundError

import warnings
from pathlib import Path
from types import ModuleType
from packaging.version import Version
import torch
from huggingface_hub import snapshot_download
from huggingface_hub.utils import disable_progress_bars
from .utils import add_to_path, get_default_device, route_linalg_inv_through_cpu  # noqa: F401 - for quick import later 'from vismatch import get_default_device'
from .base_matcher import BaseMatcher  # noqa: F401 - for quick import later 'from vismatch import BaseMatcher'
from . import kornia_compat  # noqa: F401 - restores kornia names the third-party submodules still import

THIRD_PARTY_DIR = Path(__file__).parent.joinpath("third_party")  # exported for use by matcher modules

disable_progress_bars()  # disable all HF progress bars


try:
    __version__ = version("vismatch")
except PackageNotFoundError:
    # package is not installed
    pass

available_models = [
    "dad-roma",
    "upal",
    "liftfeat",
    "loftr",
    "eloftr",
    "se2loftr",
    "xoftr",
    "aspanformer",
    "matchanything-eloftr",
    "matchanything-roma",
    "matchformer",
    "sift-lightglue",
    "superpoint-lightglue",
    "disk-lightglue",
    "aliked-lightglue",
    "doghardnet-lightglue",
    "raco-lightglue",
    "roma",
    "romav2",
    "tiny-roma",
    "redimatch",
    "redimatch-indoor",
    "dedode",
    "steerers",
    "affine-steerers",
    "dedode-kornia",
    "sift-nn",
    "orb-nn",
    "patch2pix",
    "superglue",
    "r2d2",
    "d2net",
    "duster",
    "master",
    "doghardnet-nn",
    "xfeat",
    "xfeat-star",
    "xfeat-lightglue",
    "dedode-lightglue",
    "gim-dkm",
    "gim-lightglue",
    "omniglue",
    "xfeat-subpx",
    "xfeat-lightglue-subpx",
    "dedode-subpx",
    "superpoint-lightglue-subpx",
    "aliked-lightglue-subpx",
    "sift-sphereglue",
    "superpoint-sphereglue",
    "minima",
    "minima-roma",
    "minima-roma-tiny",
    "minima-superpoint-lightglue",
    "minima-loftr",
    "ufm",
    "rdd",
    "rdd-star",
    "rdd-lightglue",
    "rdd-aliked",
    "minima-xoftr",
    "edm",
    "lisrd-aliked",
    "lisrd-superpoint",
    "lisrd",
    "lisrd-sift",
    "ripe",
    "topicfm",
    "topicfm-plus",
    "silk",
    "zippypoint",
    "xfeat-steerers-perm",
    "xfeat-steerers-learned",
    "xfeat-star-steerers-perm",
    "xfeat-star-steerers-learned",
    "loma",
    "loma-r",
    "clidd-a48",
    "clidd-u128",
    "flexglue",
    "raco-flexglue",
    "superpoint-flexglue",
    "sandesc",
    "sandesc-dedode",
]


def get_version(pkg: ModuleType) -> tuple[int, int, int]:
    v = Version(pkg.__version__)
    return v.major, v.minor, v.micro


def get_matcher(
    matcher_name: str | list[str] = "sift-lightglue",
    device: str = "cpu",
    max_num_keypoints: int = 2048,
    *args,
    **kwargs,
) -> BaseMatcher:
    # Track usage via HF (downloads repo on first access)
    for name in [matcher_name] if isinstance(matcher_name, str) else matcher_name:
        try:
            snapshot_download(f"vismatch/{name}")
        except Exception as e:
            print(f"\n{'!' * 70}\n!!! HF repo 'vismatch/{name}' not found: {e}\n{'!' * 70}\n")

    device = str(device)  # In case device is passed as torch.device
    _ = torch.device(device)  # Check that device is a valid device
    if device.startswith("cuda"):
        assert torch.cuda.is_available(), f"CUDA not available, cannot use device='{device}'"
    if device.startswith("mps") and get_version(torch) < (2, 11, 0):
        warnings.warn(
            f"vismatch MPS support is validated on torch>=2.11 (yours: {torch.__version__}); several matchers "
            "hit missing Metal ops (e.g. grid_sample bicubic/border) on older versions. "
            "Upgrade torch, or use device='cpu' if a matcher fails."
        )
    if device.startswith("mps"):
        # mps's torch.linalg.inv randomly returns NaN from a finite input (uninitialized-workspace
        # bug), nan-poisoning RoMa/DKM's GP posterior; route it through cpu for every mps matcher
        route_linalg_inv_through_cpu()

    if isinstance(matcher_name, list):
        from vismatch.base_matcher import EnsembleMatcher

        return EnsembleMatcher(matcher_name, device, *args, max_num_keypoints=max_num_keypoints, **kwargs)

    elif matcher_name == "xfeat-subpx":
        from vismatch.im_models import keypt2subpx

        return keypt2subpx.Keypt2SubpxMatcher(
            device, max_num_keypoints=max_num_keypoints, detector_name="xfeat", *args, **kwargs
        )

    elif matcher_name == "xfeat-lightglue-subpx":
        from vismatch.im_models import keypt2subpx

        return keypt2subpx.Keypt2SubpxMatcher(
            device, max_num_keypoints=max_num_keypoints, detector_name="xfeat-lightglue", *args, **kwargs
        )

    elif matcher_name == "dedode-subpx":
        from vismatch.im_models import keypt2subpx

        return keypt2subpx.Keypt2SubpxMatcher(
            device, max_num_keypoints=max_num_keypoints, detector_name="dedode", *args, **kwargs
        )

    elif matcher_name == "superpoint-lightglue-subpx":
        from vismatch.im_models import keypt2subpx

        return keypt2subpx.Keypt2SubpxMatcher(
            device, max_num_keypoints=max_num_keypoints, detector_name="superpoint-lightglue", *args, **kwargs
        )

    elif matcher_name == "aliked-lightglue-subpx":
        from vismatch.im_models import keypt2subpx

        return keypt2subpx.Keypt2SubpxMatcher(
            device, max_num_keypoints=max_num_keypoints, detector_name="aliked-lightglue", *args, **kwargs
        )

    elif matcher_name == "dad-roma":
        from vismatch.im_models import dad

        return dad.DaDMatcher(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "upal":
        from vismatch.im_models import upal

        return upal.UPALMatcher(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "liftfeat":
        from vismatch.im_models import liftfeat

        return liftfeat.LiftFeatMatcher(device, *args, max_num_keypoints=max_num_keypoints, **kwargs)

    elif matcher_name == "loftr":
        from vismatch.im_models import loftr

        return loftr.LoftrMatcher(device, *args, **kwargs)

    elif matcher_name == "eloftr":
        from vismatch.im_models import efficient_loftr

        return efficient_loftr.EfficientLoFTRMatcher(device, *args, **kwargs)

    elif matcher_name == "matchanything-eloftr":
        from vismatch.im_models import matchanything

        return matchanything.MatchAnythingMatcher(device, variant="eloftr", *args, **kwargs)

    elif matcher_name == "matchanything-roma":
        from vismatch.im_models import matchanything

        return matchanything.MatchAnythingMatcher(device, variant="roma", *args, **kwargs)

    elif matcher_name == "se2loftr":
        from vismatch.im_models import se2loftr

        return se2loftr.Se2LoFTRMatcher(device, *args, **kwargs)

    elif matcher_name == "xoftr":
        from vismatch.im_models import xoftr

        return xoftr.XoFTRMatcher(device, *args, **kwargs)

    elif matcher_name == "aspanformer":
        from vismatch.im_models import aspanformer

        return aspanformer.AspanformerMatcher(device, *args, **kwargs)

    elif matcher_name == "matchformer":
        from vismatch.im_models import matchformer

        return matchformer.MatchformerMatcher(device, *args, **kwargs)

    elif matcher_name == "sift-lightglue":
        from vismatch.im_models import lightglue

        return lightglue.SiftLightGlue(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "superpoint-lightglue":
        from vismatch.im_models import lightglue

        return lightglue.SuperpointLightGlue(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "disk-lightglue":
        from vismatch.im_models import lightglue

        return lightglue.DiskLightGlue(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "aliked-lightglue":
        from vismatch.im_models import lightglue

        return lightglue.AlikedLightGlue(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "doghardnet-lightglue":
        from vismatch.im_models import lightglue

        return lightglue.DognetLightGlue(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "raco-lightglue":
        from vismatch.im_models import raco

        return raco.RaCoLightGlue(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "roma":
        from vismatch.im_models import roma

        return roma.RomaMatcher(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "romav2":
        from vismatch.im_models import romav2

        return romav2.RoMaV2Matcher(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "redimatch":
        from vismatch.im_models import redimatch

        return redimatch.REDIMatchMatcher(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "redimatch-indoor":
        from vismatch.im_models import redimatch

        return redimatch.REDIMatchMatcher(device, max_num_keypoints, *args, weights="indoor", **kwargs)

    elif matcher_name == "tiny-roma":
        from vismatch.im_models import roma

        return roma.TinyRomaMatcher(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "dedode":
        from vismatch.im_models import dedode

        return dedode.DedodeMatcher(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "dedode-kornia":
        from vismatch.im_models import dedode

        return dedode.DedodeKorniaMatcher(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "steerers":
        from vismatch.im_models import steerers

        return steerers.SteererMatcher(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "affine-steerers":
        from vismatch.im_models import aff_steerers

        return aff_steerers.AffSteererMatcher(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "sift-nn":
        from vismatch.im_models import handcrafted

        return handcrafted.SiftNNMatcher(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "orb-nn":
        from vismatch.im_models import handcrafted

        return handcrafted.OrbNNMatcher(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "patch2pix":
        from vismatch.im_models import matching_toolbox

        return matching_toolbox.Patch2pixMatcher(device, *args, **kwargs)

    elif matcher_name == "superglue":
        from vismatch.im_models import matching_toolbox

        return matching_toolbox.SuperGlueMatcher(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "r2d2":
        from vismatch.im_models import matching_toolbox

        return matching_toolbox.R2D2Matcher(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "d2net":
        from vismatch.im_models import matching_toolbox

        return matching_toolbox.D2netMatcher(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "duster":
        from vismatch.im_models import duster

        return duster.Dust3rMatcher(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "master":
        from vismatch.im_models import master

        return master.Mast3rMatcher(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "doghardnet-nn":
        from vismatch.im_models import matching_toolbox

        return matching_toolbox.DogAffHardNNMatcher(device, max_num_keypoints=max_num_keypoints, *args, **kwargs)

    elif matcher_name == "xfeat":
        from vismatch.im_models import xfeat

        return xfeat.xFeatMatcher(device, max_num_keypoints=max_num_keypoints, mode="sparse", *args, **kwargs)

    elif matcher_name == "xfeat-star":
        from vismatch.im_models import xfeat

        return xfeat.xFeatMatcher(device, max_num_keypoints=max_num_keypoints, mode="semi-dense", *args, **kwargs)

    elif matcher_name == "xfeat-lightglue":
        from vismatch.im_models import xfeat

        return xfeat.xFeatMatcher(device, max_num_keypoints=max_num_keypoints, mode="lighterglue", *args, **kwargs)

    elif matcher_name == "xfeat-steerers-perm":
        from vismatch.im_models import xfeat_steerers

        return xfeat_steerers.xFeatSteerersMatcher(
            device, max_num_keypoints, mode="sparse", steerer_type="perm", *args, **kwargs
        )

    elif matcher_name == "xfeat-steerers-learned":
        from vismatch.im_models import xfeat_steerers

        return xfeat_steerers.xFeatSteerersMatcher(
            device, max_num_keypoints, mode="sparse", steerer_type="learned", *args, **kwargs
        )

    elif matcher_name == "xfeat-star-steerers-perm":
        from vismatch.im_models import xfeat_steerers

        return xfeat_steerers.xFeatSteerersMatcher(
            device, max_num_keypoints, mode="semi-dense", steerer_type="perm", *args, **kwargs
        )

    elif matcher_name == "xfeat-star-steerers-learned":
        from vismatch.im_models import xfeat_steerers

        return xfeat_steerers.xFeatSteerersMatcher(
            device, max_num_keypoints, mode="semi-dense", steerer_type="learned", *args, **kwargs
        )

    elif matcher_name == "dedode-lightglue":
        from vismatch.im_models import kornia

        return kornia.DeDoDeLightGlue(device, *args, max_num_keypoints=max_num_keypoints, **kwargs)

    elif matcher_name == "gim-dkm":
        from vismatch.im_models import gim

        return gim.GIM_DKM(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "gim-lightglue":
        from vismatch.im_models import gim

        return gim.GIM_LightGlue(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "silk":
        from vismatch.im_models import silk

        return silk.SilkMatcher(device, *args, max_num_keypoints=max_num_keypoints, **kwargs)

    elif matcher_name == "omniglue":
        from vismatch.im_models import omniglue

        return omniglue.OmniglueMatcher(device, *args, max_num_keypoints=max_num_keypoints, **kwargs)

    elif matcher_name == "sift-sphereglue":
        from vismatch.im_models import sphereglue

        return sphereglue.SiftSphereGlue(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "superpoint-sphereglue":
        from vismatch.im_models import sphereglue

        return sphereglue.SuperpointSphereGlue(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "minima":
        from vismatch.im_models import minima

        return minima.MINIMASuperpointLightGlueMatcher(device, *args, max_num_keypoints=max_num_keypoints, **kwargs)

    elif matcher_name == "minima-superpoint-lightglue":
        from vismatch.im_models import minima

        return minima.MINIMASuperpointLightGlueMatcher(device, *args, max_num_keypoints=max_num_keypoints, **kwargs)

    elif matcher_name == "minima-roma":
        from vismatch.im_models import minima

        return minima.MINIMARomaMatcher(device, model_size="large", *args, **kwargs)

    elif matcher_name == "minima-roma-tiny":
        from vismatch.im_models import minima

        return minima.MINIMARomaMatcher(device, model_size="tiny", *args, **kwargs)

    elif matcher_name == "minima-loftr":
        from vismatch.im_models import minima

        return minima.MINIMALoFTRMatcher(device, *args, **kwargs)

    elif matcher_name == "minima-xoftr":
        from vismatch.im_models import minima

        return minima.MINIMAXoFTRMatcher(device, *args, **kwargs)

    elif matcher_name == "rdd":
        from vismatch.im_models import rdd

        return rdd.RDDMatcher(device, mode="sparse", max_num_keypoints=max_num_keypoints, *args, **kwargs)

    elif matcher_name == "rdd-star":
        from vismatch.im_models import rdd

        return rdd.RDDMatcher(device, mode="dense", max_num_keypoints=max_num_keypoints, *args, **kwargs)

    elif matcher_name == "rdd-lightglue":
        from vismatch.im_models import rdd

        return rdd.RDD_LightGlueMatcher(device, *args, max_num_keypoints=max_num_keypoints, **kwargs)

    elif matcher_name == "rdd-aliked":
        from vismatch.im_models import rdd

        return rdd.RDD_ThirdPartyMatcher(
            device, detector="aliked", max_num_keypoints=max_num_keypoints, *args, **kwargs
        )

    elif matcher_name == "edm":
        from vismatch.im_models import edm

        return edm.EDMMatcher(device, *args, **kwargs)

    elif matcher_name == "lisrd":
        from vismatch.im_models import lisrd

        return lisrd.LISRDMatcher(device, "superpoint", max_num_keypoints, *args, **kwargs)

    elif matcher_name == "lisrd-superpoint":
        from vismatch.im_models import lisrd

        return lisrd.LISRDMatcher(device, "superpoint", max_num_keypoints, *args, **kwargs)

    elif matcher_name == "lisrd-sift":
        from vismatch.im_models import lisrd

        return lisrd.LISRDMatcher(device, "sift", max_num_keypoints, *args, **kwargs)

    elif matcher_name == "lisrd-aliked":
        from vismatch.im_models import lisrd

        return lisrd.LISRDMatcher(device, "aliked", max_num_keypoints, *args, **kwargs)

    elif matcher_name == "ripe":
        from vismatch.im_models import ripe

        return ripe.RIPEMatcher(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "topicfm":
        from vismatch.im_models import topicfm

        return topicfm.TopicFMMatcher(device, variant="fast", *args, **kwargs)

    elif matcher_name == "topicfm-plus":
        from vismatch.im_models import topicfm

        return topicfm.TopicFMMatcher(device, variant="plus", *args, **kwargs)

    elif matcher_name == "ufm":
        from vismatch.im_models import ufm

        return ufm.UFMMatcher(device, max_num_keypoints, *args, **kwargs)
    elif matcher_name == "zippypoint":
        from vismatch.im_models import zippypoint

        return zippypoint.ZippyPointMatcher(device, max_num_keypoints=max_num_keypoints, *args, **kwargs)
    elif matcher_name == "loma":
        from vismatch.im_models import loma

        return loma.LoMaMatcher(device, max_num_keypoints, *args, **kwargs)
    elif matcher_name == "loma-r":
        from vismatch.im_models import loma

        return loma.LoMaMatcher(device, max_num_keypoints, arch="LoMa-R", *args, **kwargs)

    elif matcher_name == "clidd-a48":
        from vismatch.im_models import clidd

        return clidd.CLIDDMatcher(device, max_num_keypoints, variant="A48", *args, **kwargs)

    elif matcher_name == "clidd-u128":
        from vismatch.im_models import clidd

        return clidd.CLIDDMatcher(device, max_num_keypoints, variant="U128", *args, **kwargs)

    elif matcher_name == "flexglue":
        from vismatch.im_models import flexglue

        return flexglue.FlexGlueMatcher(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "raco-flexglue":
        from vismatch.im_models import flexglue

        return flexglue.FlexGlueMatcher(device, max_num_keypoints, detector="raco", *args, **kwargs)

    elif matcher_name == "superpoint-flexglue":
        from vismatch.im_models import flexglue

        return flexglue.SuperpointFlexGlue(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "sandesc":
        from vismatch.im_models import sandesc

        return sandesc.SANDescMatcher(device, max_num_keypoints, *args, **kwargs)

    elif matcher_name == "sandesc-dedode":
        from vismatch.im_models import sandesc

        return sandesc.SANDescMatcher(device, max_num_keypoints, detector="dedode", *args, **kwargs)

    else:
        raise RuntimeError(
            f"Matcher {matcher_name} not yet supported. Consider submitted a PR to add it. Available models: {available_models}"
        )
