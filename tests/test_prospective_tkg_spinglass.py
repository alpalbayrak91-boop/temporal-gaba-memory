import unittest

from temporal_gaba_memory.prospective_tkg_spinglass import (
    build_200_500_tkg,
    ed25519_derive_keypair,
    ed25519_sign,
    ed25519_verify,
    evaluate_5seeds_3ablations,
    run_tkg_consensus_pipeline,
    signed_wheel_total_frustration_closed_form,
)


class TestProspectiveTkgSpinGlass(unittest.TestCase):
    def test_rfc8032_vector_and_dual_verifier_consistency(self) -> None:
        seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
        expected_sig = bytes.fromhex(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
            "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
        )
        sig_pure = ed25519_sign(seed, b"", force_pure=True)
        self.assertEqual(sig_pure, expected_sig)

        sk, pk = ed25519_derive_keypair("alplab-unit-test-domain")
        msg = b"bitemporal-tkg-edge-payload"
        sig_fast = ed25519_sign(sk, msg, force_pure=False)
        self.assertEqual(sig_fast, ed25519_sign(sk, msg, force_pure=True))
        self.assertTrue(ed25519_verify(pk, msg, sig_fast, force_pure=False))
        self.assertTrue(ed25519_verify(pk, msg, sig_fast, force_pure=True))
        tampered = bytearray(sig_fast)
        tampered[5] ^= 0x01
        self.assertFalse(ed25519_verify(pk, msg, bytes(tampered), force_pure=False))
        self.assertFalse(ed25519_verify(pk, msg, bytes(tampered), force_pure=True))

    def test_200_nodes_500_edges_schema_and_resolved_zero_boost(self) -> None:
        nodes, edges, genesis = build_200_500_tkg(seed=20261204)
        self.assertEqual(len(nodes), 200)
        self.assertEqual(len(edges), 500)
        self.assertEqual(len(genesis), 64)

        layers = {}
        for nd in nodes:
            layers[nd.layer] = layers.get(nd.layer, 0) + 1
            if nd.layer == "groff_commitment" and not nd.commitment_open:
                imp, act, cent, _, rec = nd.salience_5vec
                expected = 0.30 * imp + 0.25 * act + 0.20 * cent + 0.10 * rec
                self.assertAlmostEqual(nd.standing_salience(), expected, places=9)

        self.assertEqual(
            layers,
            {
                "spider_column": 60,
                "schema_org": 40,
                "mrsi_experiment": 28,
                "mrsi_role": 24,
                "groff_commitment": 48,
            },
        )

    def test_three_gate_invariants_and_receipt_completeness(self) -> None:
        metrics, receipts = run_tkg_consensus_pipeline(seed=20261204, mode="FULL")
        self.assertEqual(len(receipts), 500)
        self.assertEqual(metrics.admitted_edges, 440)
        self.assertEqual(metrics.gate_rejected_unsigned, 20)
        self.assertEqual(metrics.gate_rejected_time, 20)
        self.assertEqual(metrics.gate_rejected_provenance, 20)
        self.assertEqual(metrics.ed25519_receipts_verified, 500)
        self.assertEqual(metrics.ed25519_verification_rate, 1.0)
        self.assertEqual(metrics.ed25519_tamper_reject_rate, 1.0)
        self.assertEqual(metrics.toulouse_frustrated_triangles_after, 0)

    def test_wheel_frustration_closed_form_and_recurrence(self) -> None:
        expected_first_9 = [8, 22, 53, 129, 298, 684, 1535, 3415, 7508]
        computed = [signed_wheel_total_frustration_closed_form(n) for n in range(3, 12)]
        self.assertEqual(computed, expected_first_9)
        seq = [signed_wheel_total_frustration_closed_form(n) for n in range(3, 22)]
        for i in range(5, len(seq)):
            rec = 3 * seq[i - 1] + seq[i - 2] - 7 * seq[i - 3] + 4 * seq[i - 5]
            self.assertEqual(seq[i], rec)

    def test_five_seeds_three_ablations_sla_targets(self) -> None:
        report = evaluate_5seeds_3ablations()
        self.assertTrue(all(report["sla_gates"].values()))
        s_full = report["summary"]["FULL"]
        s_abl1 = report["summary"]["ABL1_NO_CRYPTO_PROVENANCE_GATE"]
        s_abl2 = report["summary"]["ABL2_NO_SUNFLOWER_TOULOUSE_CUT"]
        s_abl3 = report["summary"]["ABL3_NO_PROSPECTIVE_SALIENCE"]

        self.assertGreaterEqual(s_full["mean_f1"], 0.85)
        self.assertGreaterEqual(s_full["min_f1"], 0.85)
        self.assertLess(s_full["p95_latency_ms"], 250.0)
        self.assertLess(s_full["cost_usd_per_query"], 0.05)
        self.assertGreater(s_full["mean_f1"], s_abl1["mean_f1"] + 0.15)
        self.assertGreater(s_full["mean_f1"], s_abl2["mean_f1"] + 0.15)
        self.assertGreater(s_full["mean_f1"], s_abl3["mean_f1"] + 0.08)


if __name__ == "__main__":
    unittest.main(verbosity=2)
