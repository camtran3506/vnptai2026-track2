"""Unit tests for Round 2 OCR cgroup CPU limiting (3a) and .dockerignore/doc_ori defaults (3c)."""
from __future__ import annotations

import fnmatch
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from harness.ocr import (
    DET_MODEL_FILE,
    DOC_ORI_MODEL_FILE,
    HTR_ONNX_INT8_FILE,
    HTR_VOCAB_FILE,
    LocalOCREngine,
    VIETOCR_DEC_INIT_FILE,
    VIETOCR_DEC_STEP_FILE,
    VIETOCR_ENC_FILE,
    VIETOCR_VOCAB_FILE,
    _default_ocr_parallelism,
    _detect_effective_cpus,
    _resolve_num_threads,
    _resolve_ocr_parallelism,
    resolve_ocr_workers,
)

CORE_MODEL_FILES: tuple[str, ...] = (
    DET_MODEL_FILE,
    VIETOCR_ENC_FILE,
    VIETOCR_DEC_INIT_FILE,
    VIETOCR_DEC_STEP_FILE,
    VIETOCR_VOCAB_FILE,
    HTR_ONNX_INT8_FILE,
    HTR_VOCAB_FILE,
)


def _matches_dockerignore(rel_path: str, rules: list[str]) -> bool:
    """Match a POSIX relative path against active non-comment .dockerignore rules."""
    norm = rel_path.strip("/")
    ignored = False
    for raw in rules:
        negated = raw.startswith("!")
        pat = raw[1:] if negated else raw
        pat = pat.strip("/")
        matched = fnmatch.fnmatch(norm, pat) or fnmatch.fnmatch(norm, f"{pat}/*")
        if not matched and pat.startswith("**/"):
            suffix = pat[3:]
            matched = fnmatch.fnmatch(norm, suffix) or fnmatch.fnmatch(
                norm.rsplit("/", 1)[-1], suffix
            )
        if matched:
            ignored = not negated
    return ignored


class _FakeInput:
    name = "input"


class _FakeSession:
    def __init__(self, model_path: str, *_args: object, **_kwargs: object) -> None:
        self.model_path = model_path

    def get_inputs(self) -> list[_FakeInput]:
        return [_FakeInput()]


class TestRound2OcrCgroupAndDockerIgnore(unittest.TestCase):
    def test_detect_effective_cpus_flat_v2_v1_fractional_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            v2 = d / "cpu.max"
            v1_q = d / "cpu.cfs_quota_us"
            v1_p = d / "cpu.cfs_period_us"

            v2_cases = [
                ("200000 100000\n", 16, 2),
                ("100000 100000\n", 16, 1),
                ("800000 100000\n", 4, 4),
                ("max 100000\n", 12, 12),
                ("50000 100000\n", 16, 1),
                ("150000 100000\n", 16, 1),
                ("250000 100000\n", 16, 2),
                ("", 10, 10),
                ("abc def\n", 10, 10),
                ("200000 0\n", 10, 10),
                ("-1 100000\n", 10, 10),
            ]
            for content, host_n, expected in v2_cases:
                with self.subTest(v2_content=content, host_n=host_n):
                    v2.write_text(content, encoding="utf-8")
                    with patch("harness.ocr.os.sched_getaffinity", return_value=set(range(host_n)), create=True):
                        self.assertEqual(
                            _detect_effective_cpus(
                                cgroup_v2_path=v2,
                                cgroup_v1_quota_path=v1_q,
                                cgroup_v1_period_path=v1_p,
                            ),
                            expected,
                        )

            v2.unlink()
            v1_cases = [
                ("200000\n", "100000\n", 16, 2),
                ("150000\n", "100000\n", 16, 1),
                ("200000\n", "0\n", 16, 16),
                ("-1\n", "100000\n", 10, 10),
                ("bad\n", "100000\n", 10, 10),
            ]
            for q_txt, p_txt, host_n, expected in v1_cases:
                with self.subTest(v1_q=q_txt, v1_p=p_txt):
                    v1_q.write_text(q_txt, encoding="utf-8")
                    v1_p.write_text(p_txt, encoding="utf-8")
                    with patch("harness.ocr.os.sched_getaffinity", return_value=set(range(host_n)), create=True):
                        self.assertEqual(
                            _detect_effective_cpus(
                                cgroup_v2_path=v2,
                                cgroup_v1_quota_path=v1_q,
                                cgroup_v1_period_path=v1_p,
                            ),
                            expected,
                        )

            # PermissionError on restricted uid 65534 read -> host fallback
            v2.write_text("200000 100000\n", encoding="utf-8")
            with patch.object(Path, "read_text", side_effect=PermissionError("denied")):
                with patch("harness.ocr.os.sched_getaffinity", return_value=set(range(6)), create=True):
                    self.assertEqual(
                        _detect_effective_cpus(
                            cgroup_v2_path=v2,
                            cgroup_v1_quota_path=v1_q,
                            cgroup_v1_period_path=v1_p,
                        ),
                        6,
                    )

            # sched_getaffinity failure falls back to os.cpu_count() or 2
            v2.unlink()
            v1_q.unlink()
            v1_p.unlink()
            for exc in (OSError("unsupported"), AttributeError("missing")):
                with self.subTest(exc=type(exc).__name__, cpu_count=8):
                    with patch("harness.ocr.os.sched_getaffinity", side_effect=exc, create=True):
                        with patch("harness.ocr.os.cpu_count", return_value=8):
                            self.assertEqual(
                                _detect_effective_cpus(
                                    cgroup_v2_path=v2,
                                    cgroup_v1_quota_path=v1_q,
                                    cgroup_v1_period_path=v1_p,
                                ),
                                8,
                            )
                with self.subTest(exc=type(exc).__name__, cpu_count=None):
                    with patch("harness.ocr.os.sched_getaffinity", side_effect=exc, create=True):
                        with patch("harness.ocr.os.cpu_count", return_value=None):
                            self.assertEqual(
                                _detect_effective_cpus(
                                    cgroup_v2_path=v2,
                                    cgroup_v1_quota_path=v1_q,
                                    cgroup_v1_period_path=v1_p,
                                ),
                                2,
                            )

    def test_detect_effective_cpus_nested_proc_self_cgroup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            v2_root = root / "cgroup_v2"
            v1_root = root / "cgroup_v1_cpu"
            proc_cg = root / "proc_cgroup"

            # Case 1: v2 nested leaf limit with root "max"
            leaf = v2_root / "kubepods" / "pod123"
            leaf.mkdir(parents=True)
            (v2_root / "cpu.max").write_text("max 100000\n", encoding="utf-8")
            (leaf / "cpu.max").write_text("200000 100000\n", encoding="utf-8")
            proc_cg.write_text("0::/kubepods/pod123\n", encoding="utf-8")
            with patch("harness.ocr.os.sched_getaffinity", return_value=set(range(32)), create=True):
                self.assertEqual(
                    _detect_effective_cpus(
                        proc_cgroup_path=proc_cg,
                        cgroup_v2_root=v2_root,
                        cgroup_v1_cpu_root=v1_root,
                    ),
                    2,
                )

            # Case 2: v2 hierarchical parent limit with leaf "max"
            (v2_root / "kubepods" / "cpu.max").write_text("300000 100000\n", encoding="utf-8")
            (leaf / "cpu.max").write_text("max 100000\n", encoding="utf-8")
            with patch("harness.ocr.os.sched_getaffinity", return_value=set(range(32)), create=True):
                self.assertEqual(
                    _detect_effective_cpus(
                        proc_cgroup_path=proc_cg,
                        cgroup_v2_root=v2_root,
                        cgroup_v1_cpu_root=v1_root,
                    ),
                    3,
                )

            # Case 3: v2 tighter leaf overrides looser parent
            (leaf / "cpu.max").write_text("100000 100000\n", encoding="utf-8")
            with patch("harness.ocr.os.sched_getaffinity", return_value=set(range(32)), create=True):
                self.assertEqual(
                    _detect_effective_cpus(
                        proc_cgroup_path=proc_cg,
                        cgroup_v2_root=v2_root,
                        cgroup_v1_cpu_root=v1_root,
                    ),
                    1,
                )

            # Case 4: v1 nested cpu,cpuacct leaf limit
            (v2_root / "kubepods" / "cpu.max").unlink()
            (leaf / "cpu.max").unlink()
            v1_leaf = v1_root / "kubepods" / "pod123"
            v1_leaf.mkdir(parents=True)
            (v1_leaf / "cpu.cfs_quota_us").write_text("200000\n", encoding="utf-8")
            (v1_leaf / "cpu.cfs_period_us").write_text("100000\n", encoding="utf-8")
            proc_cg.write_text("4:cpu,cpuacct:/kubepods/pod123\n", encoding="utf-8")
            with patch("harness.ocr.os.sched_getaffinity", return_value=set(range(32)), create=True):
                self.assertEqual(
                    _detect_effective_cpus(
                        proc_cgroup_path=proc_cg,
                        cgroup_v2_root=v2_root,
                        cgroup_v1_cpu_root=v1_root,
                    ),
                    2,
                )

            # Case 5: traversal segments stripped defensively
            outside = root / "etc"
            outside.mkdir()
            (outside / "cpu.max").write_text("100000 100000\n", encoding="utf-8")
            proc_cg.write_text("0::/../../etc\n", encoding="utf-8")
            with patch("harness.ocr.os.sched_getaffinity", return_value=set(range(16)), create=True):
                self.assertEqual(
                    _detect_effective_cpus(
                        proc_cgroup_path=proc_cg,
                        cgroup_v2_root=v2_root,
                        cgroup_v1_cpu_root=v1_root,
                    ),
                    16,
                )

    def test_default_ocr_parallelism_bounds(self) -> None:
        expected = {
            -2: (1, 1),
            0: (1, 1),
            1: (1, 1),
            2: (2, 1),
            3: (3, 1),
            4: (2, 2),
            6: (3, 2),
            8: (4, 2),
            16: (4, 2),
            20: (4, 2),
        }
        for cpus, pair in expected.items():
            with self.subTest(cpus=cpus):
                self.assertEqual(_default_ocr_parallelism(cpus), pair)

        for cpus in range(1, 33):
            with self.subTest(invariant_cpus=cpus):
                workers, threads = _default_ocr_parallelism(cpus)
                self.assertGreaterEqual(workers, 1)
                self.assertLessEqual(workers, 4)
                self.assertGreaterEqual(threads, 1)
                self.assertLessEqual(threads, 2)
                self.assertLessEqual(workers * threads, cpus)

    def test_env_overrides_mixed_invalid_clamped_and_legacy(self) -> None:
        base_env = {
            k: v
            for k, v in os.environ.items()
            if k
            not in (
                "VNPT_OCR_THREADS",
                "ST_OSV_OCR_THREADS",
                "VNPT_OCR_WORKERS",
                "ST_OSV_OCR_WORKERS",
            )
        }
        cases = [
            ({}, 2, (2, 1)),
            ({"VNPT_OCR_WORKERS": "1", "VNPT_OCR_THREADS": "2"}, 2, (1, 2)),
            ({"VNPT_OCR_THREADS": "2"}, 2, (1, 2)),
            ({"VNPT_OCR_WORKERS": "4"}, 4, (4, 1)),
            ({"VNPT_OCR_THREADS": "4"}, 4, (1, 4)),
            ({"VNPT_OCR_WORKERS": "abc", "VNPT_OCR_THREADS": "xyz"}, 2, (2, 1)),
            ({"VNPT_OCR_WORKERS": "0", "VNPT_OCR_THREADS": "0"}, 4, (1, 1)),
            ({"VNPT_OCR_WORKERS": "99", "VNPT_OCR_THREADS": "99"}, 4, (6, 8)),
            ({"ST_OSV_OCR_WORKERS": "3", "ST_OSV_OCR_THREADS": "1"}, 4, (3, 1)),
            (
                {
                    "VNPT_OCR_WORKERS": "1",
                    "ST_OSV_OCR_WORKERS": "5",
                    "VNPT_OCR_THREADS": "2",
                    "ST_OSV_OCR_THREADS": "6",
                },
                4,
                (1, 2),
            ),
        ]
        for overrides, eff_cpus, expected in cases:
            with self.subTest(overrides=overrides, eff_cpus=eff_cpus):
                env = {**base_env, **overrides}
                with patch.dict(os.environ, env, clear=True):
                    with patch("harness.ocr._detect_effective_cpus", return_value=eff_cpus):
                        self.assertEqual(_resolve_ocr_parallelism(), expected)
                        self.assertEqual(resolve_ocr_workers(), expected[0])
                        self.assertEqual(_resolve_num_threads(), expected[1])

    def test_load_models_doc_ori_default_off_opt_in_and_cv2_thread_cap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            models_dir = Path(td)
            for name in (*CORE_MODEL_FILES, DOC_ORI_MODEL_FILE):
                (models_dir / name).write_text("dummy\n", encoding="utf-8")

            fake_cv2 = types.ModuleType("cv2")
            set_num_threads = MagicMock()
            fake_cv2.setNumThreads = set_num_threads  # type: ignore[attr-defined]

            fake_ort = types.ModuleType("onnxruntime")
            fake_ort.set_default_logger_severity = MagicMock()  # type: ignore[attr-defined]
            fake_ort.SessionOptions = MagicMock  # type: ignore[attr-defined]
            fake_ort.GraphOptimizationLevel = types.SimpleNamespace(ORT_ENABLE_ALL=99)  # type: ignore[attr-defined]
            fake_ort.InferenceSession = _FakeSession  # type: ignore[attr-defined]

            fake_rapid = types.ModuleType("rapidocr_onnxruntime")
            fake_det_mod = types.ModuleType("rapidocr_onnxruntime.ch_ppocr_det")
            fake_det_mod.TextDetector = MagicMock(return_value=object())  # type: ignore[attr-defined]

            modules = {
                "cv2": fake_cv2,
                "onnxruntime": fake_ort,
                "rapidocr_onnxruntime": fake_rapid,
                "rapidocr_onnxruntime.ch_ppocr_det": fake_det_mod,
            }
            clean_env = {k: v for k, v in os.environ.items() if k != "VNPT_OCR_ENABLE_ORI"}

            with patch.dict(sys.modules, modules):
                with patch.dict(os.environ, clean_env, clear=True):
                    engine_off = LocalOCREngine(models_dir=models_dir, num_threads=1)
                    self.assertIsNone(engine_off._doc_ori)
                    set_num_threads.assert_called_with(1)

                set_num_threads.reset_mock()
                with patch.dict(os.environ, {**clean_env, "VNPT_OCR_ENABLE_ORI": "1"}, clear=True):
                    engine_on = LocalOCREngine(models_dir=models_dir, num_threads=1)
                    self.assertIsNotNone(engine_on._doc_ori)
                    set_num_threads.assert_called_with(1)

    def test_dockerignore_rules_and_dockerfile_runtime_env(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        rules = [
            line.strip()
            for line in (repo_root / ".dockerignore").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]

        must_exclude = (
            "harness/ocr_models/htr_convtext_vnondb.onnx",
            "harness/ocr_models/hands-vnondb.pth",
            "weights/custom.pth",
            "harness/ocr_models/pp_lcnet_x1_0_doc_ori.onnx",
            "harness/ocr_models/pp_lcnet_x0_25_textline_ori.onnx",
            "harness/ocr_models/pp_doclayout_s.onnx",
            "harness/ocr_models/pp_doclayout_s_labels.txt",
            "harness/ocr_models/pp_doclayout_s_inference.yml",
            "harness/ocr_models/slanet_plus.onnx",
            "harness/ocr_models/slanet_plus_dict.txt",
            "harness/ocr_models/slanet_plus_inference.yml",
            "harness/ocr_models/latin_ppocrv5_mobile_rec.onnx",
            "harness/ocr_models/latin_ppocrv5_dict.txt",
            "harness/ocr_models/latin_ppocrv5_inference.yml",
        )
        for path in must_exclude:
            with self.subTest(exclude=path):
                self.assertTrue(_matches_dockerignore(path, rules), f"Expected ignored: {path}")

        for fname in CORE_MODEL_FILES:
            rel = f"harness/ocr_models/{fname}"
            with self.subTest(keep=rel):
                self.assertFalse(_matches_dockerignore(rel, rules), f"Core file ignored: {rel}")

        dockerfile = (repo_root / "Dockerfile").read_text(encoding="utf-8")
        for token in (
            "OMP_NUM_THREADS=1",
            "OPENBLAS_NUM_THREADS=1",
            "OPENCV_FOR_THREADS_NUM=1",
            "PYTHONDONTWRITEBYTECODE=1",
        ):
            with self.subTest(dockerfile_env=token):
                self.assertIn(token, dockerfile)


if __name__ == "__main__":
    unittest.main()
