"""Bind the requested physical GPU to the UUID actually opened by Torch."""
import os
from uuid import UUID

import torch

from utils import diag_paper_clock_alignment as inventory
from utils.a173.plan import require


def uuid_of(value):
    if isinstance(value,bytes):
        return 'GPU-'+str(UUID(bytes=value))
    text = str(value)
    return 'GPU-'+str(UUID(text[4:] if text.startswith('GPU-') else text))


def framework_uuid():
    props = torch.cuda.get_device_properties(0)
    value = getattr(props,'uuid',None)
    if value is None:
        # Older Torch builds do not expose the UUID in the Python properties.
        # Query CUDA's own visible ordinal after Torch has initialized the driver.
        import ctypes
        driver = ctypes.CDLL('libcuda.so.1')
        device = ctypes.c_int()
        raw = (ctypes.c_ubyte*16)()
        require(driver.cuDeviceGet(ctypes.byref(device),0)==0 and
                driver.cuDeviceGetUuid(ctypes.byref(raw),device)==0, 'No CUDA UUID')
        value = bytes(raw)
    return uuid_of(value)


def bind(gpu):
    require(os.environ.get('CUDA_VISIBLE_DEVICES')==gpu and torch.cuda.is_available() and
            torch.cuda.device_count()==1, 'Need exactly one visible GPU')
    rows = inventory.gpu_inventory()
    matched = [row for row in rows if gpu in (str(row['index']),row['uuid'])]
    require(len(matched)==1, 'Ambiguous or missing physical GPU')
    selected = matched[0]
    uuid = uuid_of(selected['uuid'])
    require(sum(uuid_of(row['uuid'])==uuid for row in rows)==1, 'Ambiguous physical UUID')
    require(framework_uuid()==uuid, 'Torch cuda:0 UUID differs from selected physical GPU')
    return dict(requested=gpu,index=str(selected['index']),logical=0,uuid=uuid)


def proven(cfg):
    binding = cfg.get('device_binding') or {}
    return (binding.get('logical')==0 and bool(binding.get('index')) and bool(binding.get('uuid')) and
            binding.get('requested') in (binding['index'],binding['uuid']) and
            binding['uuid']==cfg['device'].get('uuid'))
