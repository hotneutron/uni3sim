# H100 profile adapted from H200

## User request

```text
adapt the nvidia_h200 to create nvidia_h100 profile.
```

## Result

[configs/hardware/nvidia_h100.yaml](../configs/hardware/nvidia_h100.yaml) loads through `HWSpec` as `nvidia_h100`. Its aliases are `h100` and `h100-sxm-80gb`. The profile targets the local 132-SM H100 SXM 80GB HBM3 SKU.

| Property | H100 profile |
| --- | ---: |
| SMs | 132 |
| Resident threads / warps / CTAs per SM | 2048 / 64 / 32 |
| 32-bit registers per SM | 65536 |
| Shared bytes per SM / opt-in block | 233472 / 232448 |
| L2 capacity / replacement capacity | 50 MiB / 50 MiB |
| Nominal HBM3 capacity | 80 GiB |
| HBM3 read/write peak ceiling | 3.35 TB/s |
| SM / DRAM clock | 1.980 / 2.619 GHz |
| PCIe directional ceiling | 64 GB/s |
| NVLink directional ceiling | 450 GB/s inherited Hopper specification |

The H200 YAML currently models 60 MiB L2 and a 151397892096-byte nominal HBM3e capacity. These target fields are replaced. H100 peak memory bandwidth and PCIe Gen5 limits come from the [NVIDIA H100 specification](https://www.nvidia.com/en-us/data-center/h100/). The local CUDA/NVML inventory reports 132 SMs, 50 MiB L2, max SM/memory clocks of 1980/2619 MHz and PCIe Gen5 x16. Clocks are a boost-envelope model assumption; no hardware clock setting was changed. The driver reports 81559 MiB usable memory, below the profile's nominal 80 GiB physical capacity.

## Inherited service provenance

This is a **compatibility profile**. Measured launch, reduction, SFU, memory-pattern and async-copy services remain H200/Hopper proxies, with their original reference records and units. The LTS clock is also inherited H200 evidence. No new H100 service calibration or benchmark timing was used to change those values.

The adapter first validates the source H200 profile and all its mechanism references in their original physical context. It then rebuilds physical resources with the H100 limits and overrides. Recomputing H200 calibration residuals using H100 bandwidth would manufacture H100 evidence; the adapter preserves the original calibrated services instead.

The parent profile is pinned by SHA-256. An upstream profile change requires review and updating that digest. Override fields are closed and validated: wrong residency, cache size, bandwidth, types, source identity or missing provenance are rejected.

Forward's pricing core propagates profile limitations into `PredictionDiagnostics`. A previously complete input becomes `compatibility`; an already partial or aggregate input retains its source maturity and gains the hardware limitations. Caller inputs are not mutated.

H100 source/launch contracts remain separate from hardware-profile loading. The adaptation does not enable H200-only software selectors on H100. Independent H100 mechanism calibration and the AMORA kernel adapters are the remaining integration work. Cluster/multicast timing remains unsupported by the inherited model configuration.

## Loading and validation

```python
from src.kernel.hardware_spec import HWSpec
hardware = HWSpec("configs/hardware/nvidia_h100.yaml")
assert hardware.hardware_id == "nvidia_h100"
assert hardware.profile_support_level == "compatibility"
assert hardware.profile_source_hardware_id == "nvidia_h200"
```

From the Uni3Sim checkout:

```bash
python3 -B -m unittest evaluation.kernel.h100_profile_validation -v
```

The 15 checks cover physical units/capacities, parent stability, source hashes, invalid overrides, source-contract separation, Forward provenance and input immutability. The validation module lives under `evaluation/kernel/` because this source distribution ignores `/tests/`.

## Revision History

- 2026-11-27T01:07:28-08:00: Created and validated the derived H100 profile, registry aliases, physical resource rebuilding and explicit inherited-service maturity. Targeted validation: 15 checks passed.
