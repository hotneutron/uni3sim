"""H100 physical units and explicit inherited-service provenance."""
from copy import deepcopy
import hashlib
from pathlib import Path
import unittest

import yaml

from src.kernel.hardware_ids import canonical_hardware_id, EVALUATED_HARDWARE_IDS
from src.kernel.hardware_spec import HWSpec
from src.kernel.formula import PerformanceFormula
from src.kernel.model_contract import ComputeDemand, PredictionInput

ROOT=Path(__file__).resolve().parents[2]


class H100ProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=yaml.safe_load((ROOT/'configs/hardware/nvidia_h100.yaml').read_text())
        cls.h100=HWSpec(cls.config)
        cls.h200=HWSpec(ROOT/'configs/hardware/nvidia_h200.yaml')

    def test_registered_target_and_aliases_preserve_evaluation_scope(self):
        for value in ('nvidia_h100','h100','h100-sxm-80gb'):
            self.assertEqual(canonical_hardware_id(value),'nvidia_h100')
        self.assertEqual(EVALUATED_HARDWARE_IDS,('nvidia_a800','metax_c500','ascend_910b'))
        with self.assertRaises(ValueError):canonical_hardware_id('h100-nvl-94gb')

    def test_h100_residency_matches_the_native_sxm_target(self):
        h=self.h100
        self.assertEqual((h.num_compute_units,h.max_threads_per_unit,h.max_warps_per_unit,h.max_blocks_per_unit),
                         (132,2048,64,32))
        self.assertEqual((h.max_regs_per_unit,h.max_smem_per_unit_bytes,h.max_smem_per_block_bytes),
                         (65536,233472,232448))
        self.assertEqual(h._source_config['hardware_id'],'nvidia_h100')

    def test_cache_and_hbm_size_match_h100_not_the_parent(self):
        self.assertEqual(self.h100.l2_size_bytes,50*1024**2)
        self.assertEqual(self.h100.l2_replacement_capacity_bytes,50*1024**2)
        self.assertEqual(self.h100.resource_by_role('dram').size_bytes,80*1024**3)
        self.assertEqual(self.h200.l2_size_bytes,60*1024**2)
        self.assertEqual(self.h200.resource_by_role('dram').size_bytes,151397892096)

    def test_hbm_bandwidth_and_clocks_have_consistent_units(self):
        h=self.h100
        self.assertEqual(h.nominal_sm_freq_hz,1.98e9)
        self.assertEqual(h.nominal_dram_freq_hz,2.619e9)
        self.assertAlmostEqual(h.resource_by_role('dram').capacity,3.35e12,delta=1)
        self.assertAlmostEqual(h.dram_read_capacity_per_clk*h.nominal_dram_freq_hz,3.35e12,delta=1)
        self.assertAlmostEqual(h.dram_write_capacity_per_clk*h.nominal_dram_freq_hz,3.35e12,delta=1)
        self.assertEqual(h.interconnect['pcie_bw_bytes_s'],64e9)
        self.assertGreater(self.h200.resource_by_role('dram').capacity,h.resource_by_role('dram').capacity)

    def test_mechanism_records_remain_inherited_not_recalibrated(self):
        self.assertEqual(self.h100.profile_source_hardware_id,'nvidia_h200')
        self.assertEqual(self.h100.profile_support_level,'compatibility')
        self.assertEqual(self.h100.profile_source_sha256,hashlib.sha256(
            (ROOT/'configs/hardware/nvidia_h200.yaml').read_bytes()).hexdigest())
        self.assertEqual(self.h100.ordinary_u16_store_completion,self.h200.ordinary_u16_store_completion)
        self.assertTrue(self.h100.profile_limitations)

    def test_profile_derivation_does_not_enable_h200_source_contracts(self):
        name='vllm_0_11_embedding_unbound_index_select'
        self.assertTrue(self.h200.supports_source_contract(name))
        self.assertFalse(self.h100.supports_source_contract(name))

    def test_unreviewed_source_hash_is_rejected(self):
        cfg=deepcopy(self.config);cfg['derived_from']['sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'hash changed'):HWSpec(cfg)

    def test_inherited_services_cannot_be_labeled_complete(self):
        cfg=deepcopy(self.config);cfg['derived_from']['support_level']='complete'
        with self.assertRaisesRegex(ValueError,'compatibility maturity'):HWSpec(cfg)

    def test_hidden_provenance_is_rejected(self):
        cfg=deepcopy(self.config);cfg['derived_from']['limitations']=[]
        with self.assertRaisesRegex(ValueError,'explicit limitations'):HWSpec(cfg)

    def test_wrong_residency_and_noninteger_slots_are_rejected(self):
        for value in (1536,2048.0):
            cfg=deepcopy(self.config);cfg['overrides']['scheduling']['max_threads_per_unit']=value
            with self.assertRaisesRegex(ValueError,'residency|integers'):HWSpec(cfg)

    def test_parent_cache_size_cannot_leak_into_the_target(self):
        cfg=deepcopy(self.config);cfg['overrides']['resources']['l2_cache']['size_bytes']=60*1024**2
        with self.assertRaisesRegex(ValueError,'50 MiB'):HWSpec(cfg)

    def test_parent_bandwidth_cannot_leak_into_the_target(self):
        cfg=deepcopy(self.config)
        per_clock=4.8e12/2.619e9
        cfg['overrides']['resources']['dram']['throughput_per_clk']=per_clock
        cfg['overrides']['memory_subsystem'].update(dram_read_capacity_per_clk=per_clock,dram_write_capacity_per_clk=per_clock)
        with self.assertRaisesRegex(ValueError,'3.35 TB/s'):HWSpec(cfg)

    def test_unknown_or_negative_overrides_are_rejected(self):
        cfg=deepcopy(self.config);cfg['overrides']['clock_domains']['sm']=-1
        with self.assertRaisesRegex(ValueError,'finite positive'):HWSpec(cfg)
        cfg=deepcopy(self.config);cfg['overrides']['scheduling']['timing_fit_factor']=2
        with self.assertRaisesRegex(ValueError,'schema mismatch'):HWSpec(cfg)

    def typed_input(self,support='complete',limitations=()):
        h=self.h100
        demand={key:0 for key in ('l1_cache','smem','xbar','l2_cache','dram','mte3','compute_tensor',
            'compute_vector','compute_reduction','compute_fma','compute_sfu','compute_alu','warp_issue','scalar_aiv')}
        demand['compute_fma']=2
        return PredictionInput(demand_per_resource=demand,eta=1,wave_efficiency=1,active_units=1,
            sm_freq_hz=h.nominal_sm_freq_hz,dram_freq_hz=h.nominal_dram_freq_hz,grid_size=1,block_size=128,
            variant='profile_unit_test',mem_model='gpu_mshr',compute_demands=(ComputeDemand('compute_fma',2,1,1),),
            memory_paths=(),pipeline_plan=None,include_dispatch_overhead=False,support_level=support,limitations=limitations)

    def test_forward_marks_profile_compatibility_without_mutating_input(self):
        inp=self.typed_input()
        prediction=PerformanceFormula(self.h100).predict_kernel(inp)
        self.assertGreater(prediction.t_total_s,0)
        self.assertEqual(prediction.diagnostics.support_level,'compatibility')
        self.assertEqual(prediction.diagnostics.limitations,self.h100.profile_limitations)
        self.assertEqual((inp.support_level,inp.limitations),('complete',()))

    def test_forward_preserves_other_source_limitations(self):
        inp=self.typed_input('partial',('unresolved source schedule',))
        prediction=PerformanceFormula(self.h100).predict_kernel(inp)
        self.assertEqual(prediction.diagnostics.support_level,'partial')
        self.assertIn('unresolved source schedule',prediction.diagnostics.limitations)
        self.assertTrue(set(self.h100.profile_limitations)<=set(prediction.diagnostics.limitations))


if __name__=='__main__':unittest.main()
