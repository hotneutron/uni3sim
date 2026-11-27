"""Explicit, hash-pinned H100 physical adaptation of H200 service evidence."""
from copy import deepcopy
import hashlib
import math
from pathlib import Path
import re

import yaml


def _fields(name, value, required, optional=()):
    if not isinstance(value, dict):raise ValueError(f"{name} must be a mapping")
    missing=set(required)-set(value);unknown=set(value)-set(required)-set(optional)
    if missing or unknown:
        raise ValueError(f"{name} schema mismatch: missing={sorted(missing)}, unknown={sorted(unknown)}")


def resolve_h100_adaptation(config):
    """Return source-validated configuration plus explicit target provenance.

    Inherited measurement records retain their H200 identity. The returned
    configuration is validated by the unmodified H200 mechanism loaders;
    the caller then exposes H100 target identity and compatibility maturity.
    This does not authorize H200 software launch selectors on H100.
    """
    _fields('derived hardware profile',config,{'hardware_id','derived_from','overrides'})
    if config['hardware_id']!='nvidia_h100':raise ValueError('this adaptation requires nvidia_h100')
    source=config['derived_from']
    _fields('derived_from',source,{'profile','hardware_id','sha256','support_level','limitations'})
    if source['profile']!='nvidia_h200.yaml' or source['hardware_id']!='nvidia_h200':
        raise ValueError('H100 adaptation requires its explicit H200 source profile')
    if source['support_level']!='compatibility':raise ValueError('inherited H200 measurements require compatibility maturity')
    digest=source['sha256']
    if not isinstance(digest,str) or not re.fullmatch('[0-9a-f]{64}',digest):raise ValueError('invalid source profile sha256')
    limitations=source['limitations']
    if (not isinstance(limitations,list) or not limitations or
            any(not isinstance(v,str) or not v.strip() for v in limitations) or len(set(limitations))!=len(limitations)):
        raise ValueError('compatibility profile requires unique explicit limitations')
    path=Path(__file__).resolve().parents[2]/'configs/hardware'/source['profile']
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('source H200 profile hash changed; adaptation must be reviewed')
    source_config=yaml.safe_load(raw)
    if source_config['hardware_id']!=source['hardware_id']:raise ValueError('source profile hardware identity mismatch')
    expanded=deepcopy(source_config)
    overrides=config['overrides']
    _fields('H100 overrides',overrides,{'clock_domains','resources','scheduling','memory_subsystem','interconnect'})
    for section,allowed in {
        'clock_domains':{'sm','dram'},
        'scheduling':{'num_compute_units','max_warps_per_unit','max_blocks_per_unit','max_regs_per_unit',
                      'max_smem_per_unit_bytes','max_smem_per_block_bytes','max_threads_per_unit'},
        'memory_subsystem':{'dram_read_capacity_per_clk','dram_write_capacity_per_clk'},
        'interconnect':{'pcie_bw_GB_s'},
    }.items():
        _fields('H100 '+section,overrides[section],allowed)
        for key,value in overrides[section].items():
            if isinstance(value,bool) or not isinstance(value,(float,int)) or not math.isfinite(value) or value<=0:
                raise ValueError(f'H100 {section}.{key} must be finite positive')
            if section=='scheduling' and not isinstance(value,int):
                raise ValueError('H100 scheduling limits must be integers')
        expanded[section].update(overrides[section])
    _fields('H100 resources',overrides['resources'],{'l2_cache','dram'})
    _fields('H100 L2 override',overrides['resources']['l2_cache'],{'size_bytes'})
    _fields('H100 DRAM override',overrides['resources']['dram'],{'size_bytes','throughput_per_clk'})
    def visit(components):
        for component in components:
            yield component
            yield from visit(component.get('children',[]))
    components=list(visit(expanded['components']))
    for role,values in overrides['resources'].items():
        matches=[c for c in components if c.get('role')==role]
        if len(matches)!=1:raise ValueError('source resource role is not unique: '+role)
        for key,value in values.items():
            if isinstance(value,bool) or not isinstance(value,(float,int)) or not math.isfinite(value) or value<=0:
                raise ValueError('H100 resource override must be finite positive')
            if key=='size_bytes' and not isinstance(value,int):raise ValueError('resource size_bytes must be an integer')
        matches[0].update(values)
    expected={'num_compute_units':132,'max_warps_per_unit':64,'max_blocks_per_unit':32,
              'max_regs_per_unit':65536,'max_smem_per_unit_bytes':233472,
              'max_smem_per_block_bytes':232448,'max_threads_per_unit':2048}
    if overrides['scheduling']!=expected:raise ValueError('H100 SXM residency limits differ from the declared target')
    if overrides['resources']['l2_cache']['size_bytes']!=50*1024**2:
        raise ValueError('H100 target requires its 50 MiB L2 capacity')
    if overrides['resources']['dram']['size_bytes']!=80*1024**3:
        raise ValueError('H100 target requires its nominal 80 GiB HBM3 capacity')
    read=overrides['resources']['dram']['throughput_per_clk']
    if any(not math.isclose(overrides['memory_subsystem'][k],read,rel_tol=1e-12) for k in
           ('dram_read_capacity_per_clk','dram_write_capacity_per_clk')):
        raise ValueError('H100 read/write DRAM capacity must match its physical peak override')
    if not math.isclose(read*expanded['clock_domains']['dram'],3.35e12,rel_tol=1e-12):
        raise ValueError('H100 DRAM capacity must reproduce the 3.35 TB/s specification')
    target=deepcopy(expanded);target['hardware_id']=config['hardware_id']
    return source_config,target,deepcopy(source)


def initialize_h100_adaptation(hardware,config,loader):
    source_config,target_config,provenance=resolve_h100_adaptation(config)
    validated=loader(source_config)
    hardware.__dict__.update(validated.__dict__)
    # Validate mechanism records against their original measurement hardware
    # first. Reinterpreting H200 calibration residuals at H100 bandwidth would
    # manufacture H100 evidence. Rebuild only the target's physical resources;
    # inherited services remain explicit compatibility approximations.
    from src.kernel.component_tree import ComponentTree
    from src.kernel.hardware_spec import Resource
    clocks=target_config['clock_domains']
    scheduling=target_config['scheduling']
    tree=ComponentTree(target_config,Path(__file__).resolve().parents[2])
    hardware.resources=[Resource(r,clocks,scheduling['model_clock_domain'],scheduling['dram_clock_domain'])
                        for r in tree.get_flat_resources()]
    hardware._res_map={r.name:r for r in hardware.resources}
    hardware._role_map={r.role:r for r in hardware.resources}
    for key,value in config['overrides']['scheduling'].items():setattr(hardware,key,value)
    hardware.nominal_sm_freq_hz=float(clocks[scheduling['model_clock_domain']])
    hardware.nominal_dram_freq_hz=float(clocks[scheduling['dram_clock_domain']])
    hardware.l2_size_bytes=hardware.resource_by_role('l2_cache').size_bytes
    hardware.l2_replacement_capacity_bytes=hardware.l2_size_bytes
    for key,value in config['overrides']['memory_subsystem'].items():setattr(hardware,key,float(value))
    hardware.interconnect['pcie_bw_bytes_s']=config['overrides']['interconnect']['pcie_bw_GB_s']*1e9
    hardware.hardware_id=target_config['hardware_id']
    hardware._source_config=target_config
    hardware.profile_support_level=provenance['support_level']
    hardware.profile_source_hardware_id=provenance['hardware_id']
    hardware.profile_source_sha256=provenance['sha256']
    hardware.profile_limitations=tuple(provenance['limitations'])
    hardware.profile_adaptation=provenance
