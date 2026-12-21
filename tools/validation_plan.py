#!/usr/bin/env python3
"""Explain changed-input validation and select CI execution components.

Cargo dependency closure selects CPU jobs. Native requirements are reported separately;
this tool never turns a CPU result or a missing model into GPU qualification.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import fnmatch
import functools
import glob
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import stat
import subprocess
import sys
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[1]
CORE = {'memra-profile', 'memra-quant', 'memra-spec', 'memra-admit', 'memra-toolcall', 'memra-parallel', 'memra-gguf', 'memra-vocab', 'memra-reference', 'memra-tokenizer', 'memra-validate', 'memra-sampling', 'memra-net-guard'}
PORTABLE = {'memra-tier', 'memra-kv', 'memra-cli'}
NATIVE = {'memra-engine', 'memra-server', 'memra-5090', 'memra-6k', 'memra-spark', 'memra-probe'}
JOBS = ('build', 'clippy', 'server', 'engine', 'portable', 'core', 'lanes', 'arch', 'publish')
# These are executable CPU/harness contracts, not a blanket tools/** exemption.
# Their tests remain in the always-run gates job. Native reruns are named separately.
TOOL_CONTRACTS = {
    # These entries name workflow execution. Source changes still expand until
    # their own impact is modelled; only base-known unchanged steps may omit builds.
    'expert-tier-caller': {
        'workflow_only': True,
        'inputs': ['tools/run_expert_tier_contract.py', 'tools/test_expert_tier_plan_contract.py'],
        'cpu': ['python3', 'tools/run_expert_tier_contract.py'],
        'native': [],
    },
    'sft-generator-caller': {
        'workflow_only': True,
        'inputs': ['tools/run_sft_gen_contract.py', 'tools/test_sft_gen_contract.py'],
        'cpu': ['python3', 'tools/run_sft_gen_contract.py'],
        'native': [],
    },
    'score-shard-caller': {
        'workflow_only': True,
        'inputs': ['tools/run_score_shard_contract.py', 'tools/test_score_shard_contract.py'],
        'cpu': ['python3', 'tools/run_score_shard_contract.py'],
        'native': [],
    },
    'public-boundary': {
        'required': True,
        'inputs': ['tools/check-public-boundary.py', 'tools/test_public_boundary.py',
                   'tools/public-boundary-policy.toml', 'tools/public-boundary-allowlist.jsonl',
                   'tools/run_public_boundary_contract.py'],
        'cpu': ['python3', 'tools/run_public_boundary_contract.py'],
        'native': [],
    },
    'n-choice': {
        'required': True,
        'inputs': ['tools/unittest-floor.sh', 'tools/unittest_floor.py',
                   'tools/native_choices.py', 'tools/choice_verifier.py',
                   'tools/replay_native_choices.py', 'tools/replay_choice_composite.py', 'tools/test_choice_verifier.py'] + [
            'research/n-choices-528-20261003/receipts/native-final-v5/' + name
            for name in (
                'baseline.log',
                'baseline/callback-events.json',
                'baseline/env.json',
                'baseline/manifest.json',
                'baseline/metadata.toml',
                'baseline/server.log',
                'baseline/v1-chat-completions-n1/client.json',
                'baseline/v1-chat-completions-n1/headers.json',
                'baseline/v1-chat-completions-n1/request.json',
                'baseline/v1-chat-completions-n1/wire.json',
                'baseline/v1-completions-n1/client.json',
                'baseline/v1-completions-n1/headers.json',
                'baseline/v1-completions-n1/request.json',
                'baseline/v1-completions-n1/wire.json',
                'before/callback-events.json',
                'before/env.json',
                'before/manifest.json',
                'before/metadata.toml',
                'before/server.log',
                'before/v1-chat-completions-n1/client.json',
                'before/v1-chat-completions-n1/headers.json',
                'before/v1-chat-completions-n1/request.json',
                'before/v1-chat-completions-n1/wire.json',
                'before/v1-completions-n1/client.json',
                'before/v1-completions-n1/headers.json',
                'before/v1-completions-n1/request.json',
                'before/v1-completions-n1/wire.json',
                'budget.log',
                'budget/budget-singleton/client.json',
                'budget/budget-singleton/headers.json',
                'budget/budget-singleton/request.json',
                'budget/budget-singleton/wire.json',
                'budget/budget/client.json',
                'budget/budget/headers.json',
                'budget/budget/request.json',
                'budget/budget/wire.json',
                'budget/callback-events.json',
                'budget/env.json',
                'budget/manifest.json',
                'budget/metadata.toml',
                'budget/server.log',
                'cache/after/client.json',
                'cache/after/headers.json',
                'cache/after/request.json',
                'cache/after/wire.json',
                'cache/cache-proof.json',
                'cache/callback-events.json',
                'cache/env.json',
                'cache/group/client.json',
                'cache/group/headers.json',
                'cache/group/request.json',
                'cache/group/wire.json',
                'cache/hit/client.json',
                'cache/hit/headers.json',
                'cache/hit/request.json',
                'cache/hit/wire.json',
                'cache/manifest.json',
                'cache/metadata.toml',
                'cache/server.log',
                'cache/warm/client.json',
                'cache/warm/headers.json',
                'cache/warm/request.json',
                'cache/warm/wire.json',
                'candidate.log',
                'candidate/bare-default/client.json',
                'candidate/bare-default/headers.json',
                'candidate/bare-default/request.json',
                'candidate/bare-default/wire.json',
                'candidate/callback-events.json',
                'candidate/cancel-recovery/client.json',
                'candidate/cancel-recovery/headers.json',
                'candidate/cancel-recovery/request.json',
                'candidate/cancel-recovery/wire.json',
                'candidate/cancel/client.json',
                'candidate/cancel/headers.json',
                'candidate/cancel/packets.json',
                'candidate/cancel/request.json',
                'candidate/cancel/wire.sse',
                'candidate/chat-completions-greedy-n2/client.json',
                'candidate/chat-completions-greedy-n2/headers.json',
                'candidate/chat-completions-greedy-n2/request.json',
                'candidate/chat-completions-greedy-n2/wire.json',
                'candidate/chat-completions-greedy-n4/client.json',
                'candidate/chat-completions-greedy-n4/headers.json',
                'candidate/chat-completions-greedy-n4/request.json',
                'candidate/chat-completions-greedy-n4/wire.json',
                'candidate/chat-completions-greedy-n8/client.json',
                'candidate/chat-completions-greedy-n8/headers.json',
                'candidate/chat-completions-greedy-n8/request.json',
                'candidate/chat-completions-greedy-n8/wire.json',
                'candidate/chat-completions-n1-after/client.json',
                'candidate/chat-completions-n1-after/headers.json',
                'candidate/chat-completions-n1-after/request.json',
                'candidate/chat-completions-n1-after/wire.json',
                'candidate/chat-completions-n1/client.json',
                'candidate/chat-completions-n1/headers.json',
                'candidate/chat-completions-n1/request.json',
                'candidate/chat-completions-n1/wire.json',
                'candidate/chat-completions-refuse-best_of-2/client.json',
                'candidate/chat-completions-refuse-best_of-2/headers.json',
                'candidate/chat-completions-refuse-best_of-2/request.json',
                'candidate/chat-completions-refuse-best_of-2/wire.json',
                'candidate/chat-completions-refuse-n-0/client.json',
                'candidate/chat-completions-refuse-n-0/headers.json',
                'candidate/chat-completions-refuse-n-0/request.json',
                'candidate/chat-completions-refuse-n-0/wire.json',
                'candidate/chat-completions-refuse-n-9/client.json',
                'candidate/chat-completions-refuse-n-9/headers.json',
                'candidate/chat-completions-refuse-n-9/request.json',
                'candidate/chat-completions-refuse-n-9/wire.json',
                'candidate/chat-completions-sampled-repeat/client.json',
                'candidate/chat-completions-sampled-repeat/headers.json',
                'candidate/chat-completions-sampled-repeat/request.json',
                'candidate/chat-completions-sampled-repeat/wire.json',
                'candidate/chat-completions-sampled/client.json',
                'candidate/chat-completions-sampled/headers.json',
                'candidate/chat-completions-sampled/request.json',
                'candidate/chat-completions-sampled/wire.json',
                'candidate/chat-completions-seed-0/client.json',
                'candidate/chat-completions-seed-0/headers.json',
                'candidate/chat-completions-seed-0/request.json',
                'candidate/chat-completions-seed-0/wire.json',
                'candidate/chat-completions-seed-1/client.json',
                'candidate/chat-completions-seed-1/headers.json',
                'candidate/chat-completions-seed-1/request.json',
                'candidate/chat-completions-seed-1/wire.json',
                'candidate/chat-completions-seed-2/client.json',
                'candidate/chat-completions-seed-2/headers.json',
                'candidate/chat-completions-seed-2/request.json',
                'candidate/chat-completions-seed-2/wire.json',
                'candidate/chat-completions-stream-twin/client.json',
                'candidate/chat-completions-stream-twin/headers.json',
                'candidate/chat-completions-stream-twin/request.json',
                'candidate/chat-completions-stream-twin/wire.json',
                'candidate/chat-completions-stream/client.json',
                'candidate/chat-completions-stream/headers.json',
                'candidate/chat-completions-stream/packets.json',
                'candidate/chat-completions-stream/request.json',
                'candidate/chat-completions-stream/wire.sse',
                'candidate/completions-greedy-n2/client.json',
                'candidate/completions-greedy-n2/headers.json',
                'candidate/completions-greedy-n2/request.json',
                'candidate/completions-greedy-n2/wire.json',
                'candidate/completions-greedy-n4/client.json',
                'candidate/completions-greedy-n4/headers.json',
                'candidate/completions-greedy-n4/request.json',
                'candidate/completions-greedy-n4/wire.json',
                'candidate/completions-greedy-n8/client.json',
                'candidate/completions-greedy-n8/headers.json',
                'candidate/completions-greedy-n8/request.json',
                'candidate/completions-greedy-n8/wire.json',
                'candidate/completions-n1-after/client.json',
                'candidate/completions-n1-after/headers.json',
                'candidate/completions-n1-after/request.json',
                'candidate/completions-n1-after/wire.json',
                'candidate/completions-n1/client.json',
                'candidate/completions-n1/headers.json',
                'candidate/completions-n1/request.json',
                'candidate/completions-n1/wire.json',
                'candidate/completions-refuse-best_of-2/client.json',
                'candidate/completions-refuse-best_of-2/headers.json',
                'candidate/completions-refuse-best_of-2/request.json',
                'candidate/completions-refuse-best_of-2/wire.json',
                'candidate/completions-refuse-n-0/client.json',
                'candidate/completions-refuse-n-0/headers.json',
                'candidate/completions-refuse-n-0/request.json',
                'candidate/completions-refuse-n-0/wire.json',
                'candidate/completions-refuse-n-9/client.json',
                'candidate/completions-refuse-n-9/headers.json',
                'candidate/completions-refuse-n-9/request.json',
                'candidate/completions-refuse-n-9/wire.json',
                'candidate/completions-sampled-repeat/client.json',
                'candidate/completions-sampled-repeat/headers.json',
                'candidate/completions-sampled-repeat/request.json',
                'candidate/completions-sampled-repeat/wire.json',
                'candidate/completions-sampled/client.json',
                'candidate/completions-sampled/headers.json',
                'candidate/completions-sampled/request.json',
                'candidate/completions-sampled/wire.json',
                'candidate/completions-seed-0/client.json',
                'candidate/completions-seed-0/headers.json',
                'candidate/completions-seed-0/request.json',
                'candidate/completions-seed-0/wire.json',
                'candidate/completions-seed-1/client.json',
                'candidate/completions-seed-1/headers.json',
                'candidate/completions-seed-1/request.json',
                'candidate/completions-seed-1/wire.json',
                'candidate/completions-seed-2/client.json',
                'candidate/completions-seed-2/headers.json',
                'candidate/completions-seed-2/request.json',
                'candidate/completions-seed-2/wire.json',
                'candidate/completions-stream-twin/client.json',
                'candidate/completions-stream-twin/headers.json',
                'candidate/completions-stream-twin/request.json',
                'candidate/completions-stream-twin/wire.json',
                'candidate/completions-stream/client.json',
                'candidate/completions-stream/headers.json',
                'candidate/completions-stream/packets.json',
                'candidate/completions-stream/request.json',
                'candidate/completions-stream/wire.sse',
                'candidate/constrained-choices-stream/client.json',
                'candidate/constrained-choices-stream/headers.json',
                'candidate/constrained-choices-stream/packets.json',
                'candidate/constrained-choices-stream/request.json',
                'candidate/constrained-choices-stream/wire.sse',
                'candidate/constrained-choices/client.json',
                'candidate/constrained-choices/headers.json',
                'candidate/constrained-choices/request.json',
                'candidate/constrained-choices/wire.json',
                'candidate/env.json',
                'candidate/manifest.json',
                'candidate/metadata.toml',
                'candidate/n-only-default-fresh/client.json',
                'candidate/n-only-default-fresh/headers.json',
                'candidate/n-only-default-fresh/request.json',
                'candidate/n-only-default-fresh/wire.json',
                'candidate/n-only-default/client.json',
                'candidate/n-only-default/headers.json',
                'candidate/n-only-default/request.json',
                'candidate/n-only-default/wire.json',
                'candidate/server.log',
                'controls.json',
                'coverage-admission.json',
                'coverage-plan.json',
                'coverage-results.json',
                'deadline.log',
                'deadline/callback-events.json',
                'deadline/deadline-partial/client.json',
                'deadline/deadline-partial/headers.json',
                'deadline/deadline-partial/request.json',
                'deadline/deadline-partial/wire.json',
                'deadline/deadline-recovery/client.json',
                'deadline/deadline-recovery/headers.json',
                'deadline/deadline-recovery/request.json',
                'deadline/deadline-recovery/wire.json',
                'deadline/env.json',
                'deadline/manifest.json',
                'deadline/metadata.toml',
                'deadline/server.log',
                'execution-context.json',
                'expected-context.json',
                'file-sha256.json',
                'gpu-after.txt',
                'gpu-before.txt',
                'input-snapshot/cache-snapshot/choice_verifier.py',
                'input-snapshot/cache-snapshot/collect_cache.py',
                'input-snapshot/cache-snapshot/native_choices.py',
                'input-snapshot/cache-snapshot/replay_native_choices.py',
                'input-snapshot/choice_verifier.py',
                'input-snapshot/combined_native.py',
                'input-snapshot/native_choices.py',
                'input-snapshot/replay_native_choices.py',
                'input-snapshot/test_choice_verifier.py',
                'input-snapshot/validation_coverage.py',
                'job.sh',
                'kv.log',
                'kv/callback-events.json',
                'kv/env.json',
                'kv/kv-recovery/client.json',
                'kv/kv-recovery/headers.json',
                'kv/kv-recovery/request.json',
                'kv/kv-recovery/wire.json',
                'kv/kv-warm/client.json',
                'kv/kv-warm/headers.json',
                'kv/kv-warm/request.json',
                'kv/kv-warm/wire.json',
                'kv/kv/client.json',
                'kv/kv/headers.json',
                'kv/kv/request.json',
                'kv/kv/wire.json',
                'kv/manifest.json',
                'kv/metadata.toml',
                'kv/pressure.json',
                'kv/server.log',
                'phase-results.json',
                'result.json',
                'slots.log',
                'slots/callback-events.json',
                'slots/env.json',
                'slots/manifest.json',
                'slots/metadata.toml',
                'slots/occupier/client.json',
                'slots/occupier/headers.json',
                'slots/occupier/request.json',
                'slots/occupier/wire.sse',
                'slots/server.log',
                'slots/slots-contender/client.json',
                'slots/slots-contender/headers.json',
                'slots/slots-contender/request.json',
                'slots/slots-contender/wire.json',
                'slots/slots-recovery/client.json',
                'slots/slots-recovery/headers.json',
                'slots/slots-recovery/request.json',
                'slots/slots-recovery/wire.json',
                'source-binding.json',
                'state.json',
                # memra#1304: the kv phase is replayed from its recapture (the idle refusal's
                # class changed); the pointer and the recapture are inputs like the phase was.
                'superseded.json',
            )
        ] + [
            'research/admit-idle-class-20261113/rtx5090/kv/' + name
            for name in (
                'callback-events.json',
                'env.json',
                'expected-context.json',
                'kv-recovery/client.json',
                'kv-recovery/headers.json',
                'kv-recovery/request.json',
                'kv-recovery/wire.json',
                'kv-warm/client.json',
                'kv-warm/headers.json',
                'kv-warm/request.json',
                'kv-warm/wire.json',
                'kv/client.json',
                'kv/headers.json',
                'kv/request.json',
                'kv/wire.json',
                'manifest.json',
                'metadata.toml',
                'pressure.json',
                'server.log',
            )
        ],
        'cpu': ['tools/unittest-floor.sh', 'tools', 'test_choice_verifier.py', '25'],
        'native': ['Exact-source n1 before/after, shared-prefix fork, independent seeded choices, indexed termination, parent usage/reservation, slot/KV exhaustion and group cancellation/recovery on a pinned cached artifact; CPU controls do not qualify native execution'],
    },
    'tool-choice': {
        'presence': ['tools/tool-choice-gate.py', 'tools/test_tool_choice_gate.py'],
        'inputs': ['tools/unittest-floor.sh', 'tools/unittest_floor.py',
                   'tools/tool-choice-gate.py', 'tools/test_tool_choice_gate.py',
                   'tools/validation_coverage.py'] + [
            f'research/tool-choice-20261003/receipts/{run}/{name}'
            for run in ('native-v3', 'native-v4')
            for name in (
                'candidate.sha256',
                'coverage-plan.json',
                'coverage-results.json',
                'expected-context.json',
                'file-sha256.json',
                'frozen-inputs.sha256',
                'gemma/baseline/environment.json',
                'gemma/baseline/server.log',
                'gemma/candidate/environment.json',
                'gemma/candidate/server.log',
                'gpu-250ms.csv',
                'gpu-after.txt',
                'gpu-before.txt',
                'input-snapshot/test_tool_choice_gate.py',
                'input-snapshot/tool-choice-gate.py',
                'input-snapshot/validation_coverage.py',
                'qwen/baseline/environment.json',
                'qwen/baseline/server.log',
                'qwen/candidate/environment.json',
                'qwen/candidate/server.log',
                'report.json',
            )
        ] + ['research/tool-choice-20261003/receipts/native-v4/source-binding.json'],
        'cpu': ['tools/unittest-floor.sh', 'tools', 'test_tool_choice_gate.py', '16'],
        'native': ['Pinned Qwen/Gemma tool-choice streams: required/named schema and grammar engagement, single-call policy, explicit refusals, and unchanged-auto/tool-none identity with coherent receipt red controls'],
    },
    'q35-cache': {
        'required': True,
        'inputs': ['tools/unittest-floor.sh', 'tools/unittest_floor.py',
                   'tools/q35-cold-mixed-gate.py', 'tools/test_q35_cold_mixed_gate.py',
                   'research/sellgate-20260812/sellgate_replay.py', 'tools/cache_qualification.py',
                   'research/sellgate-20260812/workload.lock.json',
                   'research/spill-lead-20260919/integration-day12/integ68-q35ab/main-q35-cold-mixed.log',
                   'research/spill-lead-20260919/integration-day12/integ68-q35ab/integ68-q35-cold-mixed.log'],
        'cpu': ['tools/unittest-floor.sh', 'tools', 'test_q35_cold_mixed_gate.py', '22'],
        'native': ['Qwen3.6 MoE mixed c=4 cache/usage/golden gate on the pinned artifact'],
    },
    'cache-meter': {
        'presence': ['tools/cache-meter-gate.py', 'tools/test_cache_meter_gate.py'],
        'inputs': ['tools/unittest-floor.sh', 'tools/unittest_floor.py',
                   'tools/cache-meter-gate.py', 'tools/prometheus_metrics.py',
                   'tools/test_cache_meter_gate.py'],
        'cpu': ['tools/unittest-floor.sh', 'tools', 'test_cache_meter_gate.py', '3'],
        'native': ['Pinned local model cache-meter closed form, native/OpenAI format parity, authenticated Prometheus and exact usage/token distributions'],
    },
    'metrics-live': {
        'presence': ['tools/metrics-live-gate.py', 'tools/test_prometheus_metrics.py'],
        'inputs': ['tools/unittest-floor.sh', 'tools/unittest_floor.py',
                   'tools/metrics-live-gate.py', 'tools/prometheus_metrics.py',
                   'tools/test_prometheus_metrics.py'],
        'cpu': ['tools/unittest-floor.sh', 'tools', 'test_prometheus_metrics.py', '7'],
        'native': ['Pinned local plain/MTP lifecycle, real queue/cancellation, live capacity and owned-worker-fault assertions; CPU parser success does not qualify serving'],
    },
    'physical-gpu': {
        'required': True,
        'inputs': ['tools/unittest-floor.sh', 'tools/unittest_floor.py',
                   'tools/resolve-physical-gpu.py', 'tools/test_resolve_physical_gpu.py'],
        'cpu': ['tools/unittest-floor.sh', 'tools', 'test_resolve_physical_gpu.py', '21'],
        'native': ['Selected physical GPU refusal/ready test when resolver behavior changes'],
    },
    'gpu-lease-wrapper': {
        'required': True,
        'inputs': ['tools/unittest-floor.sh', 'tools/unittest_floor.py', 'tools/memra-gpu-run',
                   'tools/test_memra_gpu_run.py', 'tools/release_qualification.py', 'tools/qualify-release.py',
                   'tools/qualify-model-device-memory.py'],
        'cpu': ['tools/unittest-floor.sh', 'tools', 'test_memra_gpu_run.py', '26'],
        'native': ['A release capture under the wrapper on one leased RTX PRO 6000 (docs/RELEASE-QUALIFICATION.md)'],
    },
    'crates-publish': {
        'required': True,
        'inputs': ['tools/unittest-floor.sh', 'tools/unittest_floor.py', 'tools/crates_publish.py',
                   'tools/test_crates_publish.py'],
        'cpu': ['tools/unittest-floor.sh', 'tools', 'test_crates_publish.py', '25'],
        'native': [],
    },
    # Markdown links and anchors. One case of the suite checks the whole tree, so a full
    # inventory run checks every link; thin public CI runs the checker itself on each change.
    'doc-links': {
        'required': True,
        'inputs': ['tools/unittest-floor.sh', 'tools/unittest_floor.py',
                   'tools/check-doc-links.py', 'tools/test_check_doc_links.py'],
        'cpu': ['tools/unittest-floor.sh', 'tools', 'test_check_doc_links.py', '13'],
        'native': [],
    },
    'support-records': {
        'required': True,
        'inputs': ['tools/unittest-floor.sh', 'tools/unittest_floor.py',
                   'tools/check-support-states.py', 'tools/test_check_support_states.py',
                   'docs/support-records.toml', 'tools/support_record_inputs.py',
                   'tools/test_validation_support_record_inputs.py',
                   'tools/test_validation_support_source_inputs.py',
                   'tools/test_validation_support_receipt_copies.py'],
        'cpu': ['tools/unittest-floor.sh', 'tools', 'test_check_support_states.py', '21'],
        'native': [],
    },
    'serving-qualification': {
        'presence': ['tools/collect-serving-qualification.py', 'tools/test_collect_serving_qualification.py'],
        'inputs': ['tools/unittest-floor.sh', 'tools/unittest_floor.py',
                   'tools/collect-serving-qualification.py', 'tools/test_collect_serving_qualification.py',
                   'tools/cache_qualification.py'],
        'cpu': ['tools/unittest-floor.sh', 'tools', 'test_collect_serving_qualification.py', '8'],
        'native': ['Source-bound composite streaming/cache/offered-concurrency/cancellation/context collector, with the separate cache-disabled red boot'],
    },
    'background-chat-text': {
        'presence': ['tools/background-chat-text-gate.py', 'tools/test_background_chat_text_gate.py'],
        'inputs': ['tools/unittest-floor.sh', 'tools/unittest_floor.py',
                   'tools/background-chat-text-gate.py', 'tools/test_background_chat_text_gate.py', 'tools/cache_qualification.py',
                   'research/background-chat-text-20261002/tools/vendor-profile.toml'],
        'cpu': ['tools/unittest-floor.sh', 'tools', 'test_background_chat_text_gate.py', '9'],
        'native': ['Pinned-artifact fresh-boot sync/background identity and bare-default probes; paired real chat/text delivery beyond 90 seconds, tenant isolation, native-progress cancellation and exactly-one final callback'],
    },
    'sampled-mtp': {
        'presence': ['tools/collect-sampled-mtp.py', 'tools/test_collect_sampled_mtp.py',
                     'tools/sampled-mtp-requirements.txt'],
        'inputs': ['tools/unittest-floor.sh', 'tools/unittest_floor.py',
                   'tools/collect-sampled-mtp.py', 'tools/test_collect_sampled_mtp.py',
                   'tools/sampled-mtp-requirements.txt', 'tools/collect-serving-qualification.py',
                   'tools/cache_qualification.py'],
        'cpu': ['tools/unittest-floor.sh', 'tools', 'test_collect_sampled_mtp.py', '7'],
        'python_requirements': 'tools/sampled-mtp-requirements.txt',
        'native': ['Pinned positive-PMIN eager/graph/residual/bonus/zero-draft probes, distribution controls and vendor-default serving checks'],
    },
}


class Refused(ValueError):
    pass


_RUST_SCANNER = None
_SUPPORT_DATA = None
_CPU_WORKFLOW = None


def workflow_cpu_additions(before, after):
    global _CPU_WORKFLOW
    if _CPU_WORKFLOW is None:
        spec = importlib.util.spec_from_file_location(
            'cpu_workflow_inputs', Path(__file__).with_name('cpu_workflow_inputs.py'))
        _CPU_WORKFLOW = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_CPU_WORKFLOW)
    additions = set(_CPU_WORKFLOW.eligible_additions(before, after))
    if not additions or not additions <= TOOL_CONTRACTS.keys():
        raise Refused('CPU workflow addition has no registered execution contract')
    return additions


def support_record_data_inputs(tree, *, directory=False, allow_unknown_reader=False):
    global _SUPPORT_DATA
    if _SUPPORT_DATA is None:
        spec = importlib.util.spec_from_file_location(
            'support_record_data_inputs', Path(__file__).with_name('support_record_inputs.py'))
        _SUPPORT_DATA = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_SUPPORT_DATA)
    try:
        if directory:
            tree = _SUPPORT_DATA.DirectoryTree(tree)
        return _SUPPORT_DATA.resolve(tree)
    except _SUPPORT_DATA.UnmodelledReader as error:
        if allow_unknown_reader:
            return None
        raise Refused(str(error)) from error
    except _SUPPORT_DATA.InputContractError as error:
        raise Refused(str(error)) from error


def support_record_source_inputs(tree):
    global _SUPPORT_DATA
    if _SUPPORT_DATA is None:
        spec = importlib.util.spec_from_file_location(
            'support_record_data_inputs', Path(__file__).with_name('support_record_inputs.py'))
        _SUPPORT_DATA = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_SUPPORT_DATA)
    try:
        return _SUPPORT_DATA.source_docs(tree)
    except _SUPPORT_DATA.InputContractError as error:
        raise Refused(str(error)) from error


def support_record_receipt_copy_inputs(tree):
    # The preceding source-doc preflight loads the pinned helper and protects
    # metadata content reads. Transport adds no blanket content requirement.
    try:
        return _SUPPORT_DATA.receipt_copies(tree)
    except _SUPPORT_DATA.InputContractError as error:
        raise Refused(str(error)) from error


def rust_code_view(text, string_spans=None):
    global _RUST_SCANNER
    if _RUST_SCANNER is None:
        spec = importlib.util.spec_from_file_location('validation_rust_scanner', Path(__file__).with_name('skip-census.py'))
        _RUST_SCANNER = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_RUST_SCANNER)
    try:
        return _RUST_SCANNER.rust_code_view(text, string_spans)
    except _RUST_SCANNER.CensusError as error:
        raise Refused(str(error)) from error


class _RustCodeViews:
    """Pure code and literal positions, owned by one pinned plan call."""
    def __init__(self):
        self._views = {}

    def view(self, text, string_spans=None):
        if type(text) is not str or (
                string_spans is not None and type(string_spans) is not list):
            return rust_code_view(text, string_spans)
        cached = self._views.get(text)
        if cached is None:
            spans = string_spans if string_spans is not None else []
            start = len(spans)
            code = rust_code_view(text, spans)
            cached = (code, tuple(spans[start:]))
            self._views[text] = cached
        elif string_spans is not None:
            string_spans.extend(cached[1])
        return cached[0]


def read_local_input(root, name, *, binary=False):
    """Read a regular file anchored below the trusted root, without following links."""
    root = Path(root).resolve()
    if not isinstance(name, str) or not name or any(c in name for c in '\n\r\t\0\\'):
        raise Refused('noncanonical local input path')
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts or path.as_posix() != name or name == '.':
        raise Refused('noncanonical local input path: ' + name)
    parent = leaf = None
    try:
        parent = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        for part in path.parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            os.close(parent)
            parent = child
        info = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode):
            raise Refused('local input contains a symlink or is not a regular file: ' + name)
        leaf = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        if not stat.S_ISREG(os.fstat(leaf).st_mode):
            raise Refused('local input is not a regular file: ' + name)
        with os.fdopen(leaf, 'rb' if binary else 'r') as source:
            leaf = None
            return source.read()
    except OSError as error:
        raise Refused('local input is missing, nonregular or contains a symlink: ' + name) from error
    finally:
        if leaf is not None:
            os.close(leaf)
        if parent is not None:
            os.close(parent)


def git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args], stderr=subprocess.PIPE)


GIT = '/usr/bin/git'


@functools.lru_cache(maxsize=None)
def git_version(git):
    """The (major, minor) of a Git binary, or (0, 0) when its version line does not parse."""
    line = subprocess.check_output([git, '--version'], stderr=subprocess.PIPE, timeout=10)
    match = re.match(rb'git version (\d+)\.(\d+)', line)
    return (int(match[1]), int(match[2])) if match else (0, 0)


def local_git_command(repo, git=None):
    """`git -C repo` and the environment that read local objects only. Git 2.45 and later take
    `--no-lazy-fetch`. Older Git has no switch, so the reader runs with every transport refused
    (`GIT_ALLOW_PROTOCOL=none`): a missing object in a partial clone then reads `missing`, which
    the batch parser refuses, instead of being fetched."""
    git = git or GIT
    if git_version(git) >= (2, 45):
        return [git, '--no-lazy-fetch', '-C', str(repo)], None
    return [git, '-C', str(repo)], {**os.environ, 'GIT_ALLOW_PROTOCOL': 'none'}


def git_text_batch(repo, requests):
    """Keep a builtin Git reader inside the existing tracked CLI group.

    The read has 110 seconds of wall time and each of the two teardown arms
    five. They were sized to fit the public-ci witness's 120-second wall bound
    on one child. That bound is gone (memra#1291: the witness reads CPU
    progress), so these are this reader's own wall bounds now. The version
    probe (`git_version`, once per binary, 10 s) runs before them. Local
    objects never trigger lazy fetch (`local_git_command`).
    """
    argv, env = local_git_command(repo)
    command = [*argv, 'cat-file', '--batch']
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, start_new_session=False, env=env)
    primary_error = None
    cleanup_errors = []
    try:
        output, errors = process.communicate(input=requests, timeout=110)
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command, output=output, stderr=errors)
        return subprocess.CompletedProcess(command, process.returncode, output, errors)
    except BaseException as error:
        primary_error = error
        try:
            process.terminate()
        except ProcessLookupError:
            pass
        except OSError as cleanup_error:
            cleanup_errors.append(type(cleanup_error).__name__)
        try:
            process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            except OSError as cleanup_error:
                cleanup_errors.append(type(cleanup_error).__name__)
            try:
                process.communicate(timeout=5)
            except (OSError, subprocess.TimeoutExpired) as cleanup_error:
                cleanup_errors.append(type(cleanup_error).__name__)
        except OSError as cleanup_error:
            cleanup_errors.append(type(cleanup_error).__name__)
        raise
    finally:
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError as cleanup_error:
                    cleanup_errors.append(type(cleanup_error).__name__)
        if cleanup_errors:
            detail = 'owned Git batch cleanup failed: ' + ', '.join(cleanup_errors)
            if primary_error is not None:
                primary_error.add_note(detail)
            else:
                raise Refused(detail)


def _non_nested_batches(prefixes):
    """Split paths into ls-tree calls in which no path is an ancestor of another: every path that
    is no other path's ancestor in one call, then the ancestors one depth at a time (paths of one
    depth cannot nest). A census over tens of thousands of paths stays a handful of calls."""
    names = list(dict.fromkeys(prefixes))
    parents = set(names) & {str(p) for n in names for p in PurePosixPath(n).parents}
    batches = [tuple(n for n in names if n not in parents)]
    for depth in sorted({p.count('/') for p in parents}):
        batches.append(tuple(sorted(p for p in parents if p.count('/') == depth)))
    return [batch for batch in batches if batch]


class Tree:
    def __init__(self, repo, ref):
        self.repo, self.ref = Path(repo), ref
        self.cache = {}
        self.prefetched = {}

    def prefetch_text(self, paths):
        """Batch only pinned Git reads; decoding and local observations stay fresh."""
        paths = list(dict.fromkeys(path for path in paths if path not in self.cache))
        if (not paths or not re.fullmatch(r'[0-9a-f]{40}', self.ref)
                or any('\n' in path or '\r' in path for path in paths)):
            return
        requests = ''.join(f'{self.ref}:{path}\n' for path in paths).encode()
        # communicate drains both pipes concurrently. Writing all requests first
        # and then reading stdout can deadlock when a blob fills the output pipe.
        result = git_text_batch(self.repo, requests)
        data, offset, staged = result.stdout, 0, {}
        for path in paths:
            end = data.find(b'\n', offset)
            if end < 0:
                raise Refused('incomplete immutable source batch header')
            fields = data[offset:end].split()
            if (len(fields) != 3 or fields[1] != b'blob' or not fields[2].isdigit()
                    or not re.fullmatch(rb'[0-9a-f]{40}', fields[0])):
                raise Refused('invalid immutable source batch header')
            size, start = int(fields[2]), end + 1
            offset = start + size
            if offset >= len(data) or data[offset:offset + 1] != b'\n':
                raise Refused('incomplete immutable source batch body')
            staged[path] = data[start:offset]
            offset += 1
        if offset != len(data):
            raise Refused('unexpected immutable source batch trailer')
        self.prefetched.update(staged)

    def read(self, path):
        if path not in self.cache:
            raw = self.prefetched.pop(path, None)
            if raw is None:
                raw = git(self.repo, 'show', f'{self.ref}:{path}')
            self.cache[path] = raw.decode()
        return self.cache[path]

    def read_bytes(self, path):
        return git(self.repo, 'show', f'{self.ref}:{path}')

    def input_modes(self, *prefixes, recursive=True):
        args = ['--literal-pathspecs', 'ls-tree']
        if recursive:
            args.append('-r')
        # Non-recursive: given a directory and a path inside it in one call, git ls-tree descends
        # into the directory and lists its children instead of the directory's own entry, so a
        # nested receipt root read as missing. No call may hold a path and its ancestor.
        batches = [prefixes] if recursive else _non_nested_batches(prefixes)
        result = {}
        for batch in batches:
            for row in git(self.repo, *args, '-z', self.ref, '--', *batch).split(b'\0'):
                if row:
                    metadata, path = row.split(b'\t', 1)
                    name = path.decode()
                    if recursive or name in batch:
                        result[name] = metadata.split()[0].decode()
        return result

    def ignored_paths(self, *prefixes):
        return []

    def paths(self, *prefixes):
        return [x.decode() for x in git(self.repo, 'ls-tree', '-r', '--name-only', '-z',
                                       self.ref, '--', *prefixes).split(b'\0') if x]

    def symlinks(self, *prefixes):
        result = {}
        for row in git(self.repo, 'ls-tree', '-r', '-z', self.ref, '--', *prefixes).split(b'\0'):
            if row:
                metadata, path = row.split(b'\t', 1)
                if metadata.startswith(b'120000 '):
                    name = path.decode(); result[name] = self.read(name)
        return result

    def symlinks_exact(self, paths):
        # Only the names asked. One `git ls-tree` over a set that holds a directory and a path
        # inside it lists the directory's other children too, so a symlink beside an asked path
        # was reported, and the caller refused a tree the worktree variant accepts (memra#1298).
        # The non-recursive listing never puts a path and its ancestor in one call and keeps
        # only the names it was given.
        modes = self.input_modes(*sorted(paths), recursive=False)
        return {name: self.read(name) for name in sorted(modes) if modes[name] == '120000'}


_INDEX_GITLINKS = {}


def _index_gitlinks(repo):
    """Gitlink (submodule) paths in `repo`'s index, read once per index content.

    `LocalTree.input_modes` used to run `git ls-files --stage -- <path>` for every query, and each
    run reads the whole index: the public CI witness made 396 such single-leaf queries per run on a
    202k-entry index. The cache is keyed on a SHA-256 of the index bytes, so any rewrite of the
    index, including one that keeps its size and resets its mtime, reads it again. Hashing the
    index is much cheaper than one `ls-files` run. The paths are the 160000 entries
    `ls-files --stage` lists.
    """
    index = Path(git(repo, 'rev-parse', '--path-format=absolute', '--git-path', 'index').decode().strip())
    try:
        key = (str(repo), hashlib.sha256(index.read_bytes()).hexdigest())
    except FileNotFoundError:
        key = (str(repo), None)
    if key not in _INDEX_GITLINKS:
        links = set()
        for row in git(repo, 'ls-files', '--stage', '-z').split(b'\0'):
            if row:
                metadata, name = row.split(b'\t', 1)
                if metadata.startswith(b'160000 '):
                    links.add(name.decode())
        _INDEX_GITLINKS.clear()
        _INDEX_GITLINKS[key] = frozenset(links)
    return _INDEX_GITLINKS[key]


def _literal_prefix(prefix):
    """A canonical repository path, which a Git pathspec and a literal prefix match the same way."""
    return (isinstance(prefix, str) and prefix not in ('', '.') and not prefix.startswith((':', '/'))
            and not prefix.endswith('/') and not any(c in prefix for c in '*?[\\'))


class LocalTree(Tree):
    def __init__(self, repo):
        super().__init__(repo, 'WORKTREE')

    def read(self, path):
        return read_local_input(self.repo, path)

    def read_bytes(self, path):
        return read_local_input(self.repo, path, binary=True)

    def input_modes(self, *prefixes, recursive=True):
        paths = set(prefixes)
        if recursive:
            def enumeration_error(error):
                raise error

            paths = set()
            for prefix in prefixes:
                root = self.repo / prefix
                if root.is_symlink() or not root.is_dir():
                    paths.add(prefix)
                    continue
                for directory, dirs, files in os.walk(root, followlinks=False, onerror=enumeration_error):
                    for name in dirs + files:
                        path = Path(directory) / name
                        if path.is_symlink() or not path.is_dir():
                            paths.add(str(path.relative_to(self.repo)))
        result = {}
        for name in paths:
            try:
                mode = (self.repo / name).lstat().st_mode
            except FileNotFoundError:
                continue
            if stat.S_ISREG(mode) and not os.access(self.repo / name, os.R_OK):
                result[name] = 'unreadable'
                continue
            result[name] = ('120000' if stat.S_ISLNK(mode) else '040000' if stat.S_ISDIR(mode)
                            else '100755' if stat.S_ISREG(mode) and mode & stat.S_IXUSR
                            else '100644' if stat.S_ISREG(mode) else 'unsupported')
        if prefixes and all(_literal_prefix(prefix) for prefix in prefixes):
            for name in _index_gitlinks(self.repo):
                if name in prefixes or (recursive and any(
                        name.startswith(prefix + '/') for prefix in prefixes)):
                    result[name] = '160000'
            return result
        # A pathspec that is not a plain path (empty, '.', a glob, magic, a trailing slash) keeps
        # Git's own matching, exactly as before the cache.
        for row in git(self.repo, 'ls-files', '--stage', '-z', '--', *prefixes).split(b'\0'):
            if row:
                metadata, name = row.split(b'\t', 1)
                if metadata.startswith(b'160000 ') and (recursive or name.decode() in prefixes):
                    result[name.decode()] = '160000'
        return result

    def ignored_paths(self, *prefixes):
        return [p.decode() for p in git(self.repo, 'ls-files', '--others', '--ignored',
                                       '--exclude-standard', '-z', '--', *prefixes).split(b'\0') if p]

    def paths(self, *prefixes):
        return [x.decode() for x in git(self.repo, 'ls-files', '--cached', '--others',
                                       '--exclude-standard', '-z', '--', *prefixes).split(b'\0') if x]

    def symlinks(self, *prefixes):
        return {p: os.readlink(self.repo / p) for p in self.paths(*prefixes) if (self.repo / p).is_symlink()}

    def symlinks_exact(self, paths):
        return {p: os.readlink(self.repo / p) for p in paths if (self.repo / p).is_symlink()}


def workspace(tree):
    manifest = tomllib.loads(tree.read('Cargo.toml'))
    members = manifest.get('workspace', {}).get('members')
    if not isinstance(members, list) or not members:
        raise Refused('workspace member list unavailable')
    packages, owners, manifests = {}, {}, {}
    workspace_deps = manifest.get('workspace', {}).get('dependencies', {})
    for member in members:
        if not isinstance(member, str) or any(c in member for c in '*?[\n') or '..' in PurePosixPath(member).parts:
            raise Refused('unmodelled workspace member')
        data = tomllib.loads(tree.read(member + '/Cargo.toml'))
        name = data['package']['name']
        if not re.fullmatch(r'memra-[a-z0-9-]+', name) or name in packages:
            raise Refused('unknown or duplicate workspace package')
        packages[name], owners[member], manifests[name] = set(), name, data

    def visit(data, result):
        for key, value in data.items():
            if key in ('dependencies', 'dev-dependencies', 'build-dependencies'):
                for alias, dependency in value.items():
                    if isinstance(dependency, dict) and dependency.get('workspace'):
                        dependency = workspace_deps[alias]
                    actual = dependency.get('package', alias) if isinstance(dependency, dict) else alias
                    if actual in packages:
                        result.add(actual)
                    elif isinstance(dependency, dict) and 'path' in dependency:
                        raise Refused('unmodelled local dependency: ' + alias)
            elif isinstance(value, dict):
                visit(value, result)

    for name, data in manifests.items():
        visit(data, packages[name])
    return packages, owners


def owner(path, owners):
    matches = [name for prefix, name in owners.items() if path.startswith(prefix + '/')]
    if len(matches) > 1:
        raise Refused('ambiguous package ownership')
    return matches[0] if matches else None


def include_argument(argument, package_root, generated_env=()):
    argument = argument.strip().rstrip(',').strip()
    raw = re.fullmatch(r'r(\#*)"(.*)"\1', argument, re.S)
    if raw:
        return raw.group(2)
    if argument.startswith('"') and argument.endswith('"'):
        literal = argument[1:-1]
        # Complex Rust escapes are deliberately not guessed. The unresolved expression
        # expands validation rather than misidentifying a physical input.
        if '\\' in literal:
            raise Refused('escaped Rust include path needs an explicit input contract')
        try:
            return json.loads('"' + literal + '"')
        except json.JSONDecodeError as error:
            raise Refused('unresolved Rust include string') from error
    env = re.fullmatch(r'env!\s*\(\s*"([A-Z0-9_]+)"\s*\)', argument)
    if env:
        if env.group(1) == 'CARGO_MANIFEST_DIR':
            return '\0REPO/' + package_root
        if env.group(1) == 'OUT_DIR' or env.group(1) in generated_env:
            return '\0GENERATED'
        raise Refused('include depends on unregistered environment input: ' + env.group(1))
    concat = re.fullmatch(r'concat!\s*\((.*)\)', argument, re.S)
    if concat:
        body = concat.group(1)
        code = rust_code_view(body)
        depth, start, pieces = 0, 0, []
        for i, char in enumerate(code):
            if char == '(':
                depth += 1
            elif char == ')':
                depth -= 1
            elif char == ',' and depth == 0:
                pieces.append(body[start:i]); start = i + 1
        if body[start:].strip():
            pieces.append(body[start:])
        return ''.join(include_argument(piece, package_root, generated_env) for piece in pieces)
    raise Refused('unresolved include expression')


BUILD_INPUT_CONTRACTS = 'tools/validation_inputs.json'
_CONTRACT_LISTS = {'build_scripts': ('generated_env', 'external_inputs'), 'dynamic_includes': ('inputs',)}


def _contract_registry(raw):
    """{section: {path: contract}} of a v1 contract registry, or None when `raw` is not one."""
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):  # RecursionError: deeply nested JSON
        return None
    if type(data) is not dict or data.get('schema') != 'memra-validation-build-inputs-v1':
        return None
    registry = {}
    for section, lists in _CONTRACT_LISTS.items():
        rows = data.get(section, {})
        if type(rows) is not dict or any(
                type(c) is not dict or type(c.get('sha256')) is not str
                or (section == 'build_scripts' and type(c.get('package')) is not str)
                or any(type(c.get(k)) is not list or any(type(v) is not str for v in c[k]) for k in lists)
                for c in rows.values()):
            return None
        registry[section] = rows
    return registry


def build_input_contracts(tree):
    """The contracts that may admit a build script or dynamic include of `tree`, as
    {section: {path: [contract, ...]}}. A contract admits a source whose sha256 it pins.

    The running tool's own registry always applies, read with the local-input checks. A
    commit Tree adds the commit's own registry. A re-pin in the running tool then cannot
    refuse an older commit whose sources match their own pins, and a commit cannot drop an
    input the running registry declares for the same bytes. The commit's registry counts
    only as a regular blob holding a v1 registry; otherwise it adds nothing and the running
    tool's answer stands.
    """
    running = _contract_registry(read_local_input(Path(__file__).parent, 'validation_inputs.json'))
    if running is None:
        raise Refused('unrecognized build input contracts')
    registries = [running]
    if isinstance(tree, Tree) and not isinstance(tree, LocalTree):
        entry = git(tree.repo, '--literal-pathspecs', 'ls-tree', '-z', tree.ref, '--',
                    BUILD_INPUT_CONTRACTS).split(b'\0')[0]
        meta, _, name = entry.partition(b'\t')
        fields = meta.split()
        # Git holds no FIFO or device; a link, gitlink or directory is not a registry. Reading
        # the blob id ls-tree named keeps a moving ref from swapping the bytes.
        if (name == BUILD_INPUT_CONTRACTS.encode() and len(fields) == 3
                and fields[0] in (b'100644', b'100755') and fields[1] == b'blob'):
            own = _contract_registry(git(tree.repo, 'cat-file', 'blob', fields[2].decode()))
            if own is not None:
                registries.append(own)
    merged = {section: defaultdict(list) for section in _CONTRACT_LISTS}
    for registry in registries:
        for section, rows in registry.items():
            for path, contract in rows.items():
                merged[section][path].append(contract)
    return merged


def included_inputs(tree, owners, *, code_views=None, reads=None):
    """Literal includes, including old-tree consumers of deleted/renamed fixtures.

The census does not exempt arbitrary research data. Unknown non-document inputs still
expand to all jobs. Build-generated flag data is explicitly registered below.
`reads` (a predicate on the source path) limits which sources count as readers; CI plans
take every one, the push gate leaves out test sources (change_impact.crate_inputs_at).
"""
    inputs = defaultdict(set)
    source_consumers = defaultdict(set)
    links = tree.symlinks()
    runtime_paths = None
    def linked_input(path):
        fixed_prefix = re.split(r'[\[{}*?]', path, maxsplit=1)[0].rstrip('/')
        return any(path == alias or path.startswith(alias + '/')
                   or alias.startswith(path.rstrip('/') + '/')
                   or (fixed_prefix != path and
                       (alias.startswith(fixed_prefix) or fixed_prefix.startswith(alias + '/')))
                   or fnmatch.fnmatchcase(alias, path)
                   or fnmatch.fnmatchcase(alias, path.rstrip('/') + '/**') for alias in links)

    def runtime_target(path):
        nonlocal runtime_paths
        parts = []
        for part in path.split('/'):
            if part in ('', '.'):
                continue
            if part == '..':
                if not parts:
                    raise Refused('runtime fixture path escapes repository: ' + path)
                parent = '/'.join(parts)
                if any(re.search(r'[{}*?\[]', component) for component in parts):
                    raise Refused('runtime fixture parent traversal depends on a pattern: ' + path)
                # The filesystem follows symlinks before applying '..'. Check the
                # traversed spelling, including prefixes normalized so far, before
                # removing anything. Lexical cancellation alone is not proof.
                if linked_input(parent):
                    raise Refused('runtime fixture parent traversal contains a symlink: ' + path)
                if runtime_paths is None:
                    runtime_paths = tree.paths()
                if not any(candidate.startswith(parent + '/') for candidate in runtime_paths):
                    raise Refused('runtime fixture parent directory is unresolved: ' + parent)
                parts.pop()
            else:
                parts.append(part)
        return '/'.join(parts)

    for path in links:
        package = owner(path, owners)
        if package is None:
            continue
        # Source module resolution through symlinks depends on both lexical and
        # physical locations. Until that transitive graph is modelled, expand.
        raise Refused('crate symlink needs a transitive input contract: ' + path)
    contracts = build_input_contracts(tree)
    generated = defaultdict(set)
    for prefix, package in owners.items():
        manifest = tomllib.loads(tree.read(prefix + '/Cargo.toml'))
        build = manifest.get('package', {}).get('build', 'build.rs')
        if build is False:
            continue
        if not isinstance(build, str):
            raise Refused('unmodelled build script declaration')
        path = posixpath.normpath(prefix + '/' + build)
        if path not in tree.paths(prefix):
            if build != 'build.rs':
                raise Refused('declared build script missing')
            continue
        source_sha = hashlib.sha256(tree.read(path).encode()).hexdigest()
        # Admission needs a pin of these bytes at this path that names the package. Every pin of
        # these bytes still applies, at any path and under any name, so moving the script or
        # renaming the package cannot drop what another pin declares for them.
        if not any(c['sha256'] == source_sha and c['package'] == package
                   for c in contracts['build_scripts'].get(path, ())):
            raise Refused('build-script input contract changed or missing: ' + path)
        matching = [c for pins in contracts['build_scripts'].values() for c in pins if c['sha256'] == source_sha]
        # A generated name lets the census skip an include, so it narrows: a name counts only
        # when every matching contract lists it. Inputs widen, so they take the union.
        generated[package].update(set.intersection(*(set(c['generated_env']) for c in matching)))
        for contract in matching:
            for external in contract['external_inputs']:
                inputs[external].add(package)
    options = ['--untracked'] if isinstance(tree, LocalTree) else []
    refs = [] if isinstance(tree, LocalTree) else [tree.ref]
    result = subprocess.run(['git', '-C', str(tree.repo), 'grep', '-l', '-z', *options, '-E',
                             r'include|path|research|docs', *refs, '--', 'crates'],
                            capture_output=True, check=False)
    if result.returncode not in (0, 1):
        raise Refused('include census failed')
    pattern = re.compile(r'\b(include(?:_str|_bytes)?)\s*!\s*\(')
    matches = [raw.decode() if isinstance(tree, LocalTree) else raw.decode().split(':', 1)[1]
               for raw in result.stdout.split(b'\0') if raw]
    if reads is not None:
        matches = [m for m in matches if reads(m)]
    if type(tree) is Tree:
        tree.prefetch_text(matches)
    reader_pins = defaultdict(list)
    for pins in contracts['dynamic_includes'].values():
        for contract in pins:
            reader_pins[contract['sha256']].append(contract)
    for path in matches:
        # A vendored upstream tree (a crate's third_party/, such as the CUTLASS headers) holds C
        # and C++ sources, whose nested-looking comments Rust's lexer reads as unterminated. Only
        # Rust can hold an include macro or a path attribute, so its non-Rust files are skipped;
        # a Rust file there is scanned like any other.
        if '/third_party/' in path and not path.endswith('.rs'):
            continue
        package = owner(path, owners)
        if package is None:
            raise Refused('include has no package owner')
        source = tree.read(path)
        source_sha = hashlib.sha256(source.encode()).hexdigest() if reader_pins else None
        # A pin at this path admits the reader's unresolved includes. Every pin of these bytes, at
        # any path, declares what the reader reads, and its inputs apply even when an include
        # resolves another way, as through a generated name only a changed build script declares.
        pinned = any(c['sha256'] == source_sha for c in contracts['dynamic_includes'].get(path, ()))
        for contract in reader_pins.get(source_sha, ()):
            for input_pattern in contract['inputs']:
                inputs[input_pattern].add(package)
        string_spans = []
        code = (code_views.view(source, string_spans) if code_views is not None
                else rust_code_view(source, string_spans))
        prefix = next(k for k, v in owners.items() if v == package)
        # A conditional path can select a module whose own includes are outside
        # the scanned crate. Do not guess cfg truth or treat it as a data reader.
        for match in re.finditer(r'#\s*\[\s*(?:r#)?cfg_attr\b', code):
            end, depth = match.end(), 1
            while end < len(code) and depth:
                if code[end] == '[':
                    depth += 1
                elif code[end] == ']':
                    depth -= 1
                end += 1
            if depth:
                raise Refused('unterminated conditional Rust attribute')
            if re.search(r'\bpath\s*=', code[match.end():end - 1]):
                raise Refused('conditional Rust module path needs a transitive input contract')
        literals = []
        for match in pattern.finditer(code):
            start, end, depth = match.end(), match.end(), 1
            while end < len(code) and depth:
                if code[end] == '(':
                    depth += 1
                elif code[end] == ')':
                    depth -= 1
                end += 1
            if depth:
                raise Refused('unterminated include expression')
            try:
                literal = include_argument(source[start:end - 1], prefix, generated[package])
            except Refused as error:
                if pinned:
                    continue  # its inputs were added above
                raise Refused(f'{path}:{source.count(chr(10), 0, start) + 1}: {error}') from error
            if literal.startswith('\0GENERATED'):
                continue  # the build-script contract below owns these inputs
            literals.append((literal, match.group(1) == 'include'))
        for match in re.finditer(r'#\s*\[\s*(?:r#)?path\s*=', code):
            spans = [(start, end) for start, end in string_spans
                     if start >= match.end() and not code[match.end():start].strip()]
            if not spans:
                raise Refused('unresolved Rust module path attribute')
            start, end = spans[0]
            literals.append((include_argument(source[start:end], prefix, generated[package]), True))
        for literal, compiled_source in literals:
            if literal.startswith('\0REPO/'):
                spelling = literal[len('\0REPO/'):]
            elif literal.startswith('/'):
                raise Refused('absolute include is outside the declared checkout')
            else:
                spelling = posixpath.join(posixpath.dirname(path), literal)
            if '\0' in spelling:
                raise Refused('include escapes repository')
            # Check the complete resolved literal before cancelling parents. Rust
            # follows aliases first, including ones hidden across concat! pieces.
            target = runtime_target(spelling)
            if linked_input(target):
                raise Refused('included symlink needs a transitive input contract: ' + target)
            if compiled_source:
                target_owner = owner(target, owners)
                if target_owner is None:
                    raise Refused('external Rust source needs a transitive input contract: ' + target)
                if target_owner != package:
                    # The complete source-owning crate is scanned below. Treat all its
                    # source and external inputs as dependencies of the textual reader,
                    # even without a Cargo dependency declaration.
                    target_prefix = next(k for k, v in owners.items() if v == target_owner)
                    inputs[target_prefix + '/**'].add(package)
                    source_consumers[target_owner].add(package)
            inputs[target].add(package)
        # Runtime test/fixture readers also matter even when they do not use include!.
        # Rooted literals and formatted prefixes conservatively reach their package.
        # Bare directory names cover the whole subtree; comments and generated-source
        # strings cannot create fake references because the lexer supplies literal spans.
        for start, end in string_spans:
            token = source[start:end]
            if token.startswith(('br', 'cr', 'b"', 'c"')):
                continue
            try:
                value = include_argument(token, prefix, generated[package])
            except Refused:
                continue
            if value in ('research', 'docs'):
                if linked_input(value):
                    raise Refused('runtime fixture subtree contains a symlink: ' + value)
                inputs[value + '/**'].add(package)
            elif '://' not in value and re.search(r'(?:^|/)(?:research|docs)/', value):
                # A format parameter cannot establish a narrower dependency than its
                # fixed prefix. This can select extra work, never omit a consumer.
                match = re.search(r'(?:research|docs)/', value)
                rooted = value[match.start():]
                if linked_input(rooted):
                    raise Refused('runtime fixture symlink needs an input contract: ' + rooted)
                rooted = runtime_target(rooted)
                if linked_input(rooted):
                    raise Refused('normalized runtime fixture symlink needs an input contract: ' + rooted)
                if not rooted:
                    inputs['**'].add(package)
                    continue
                # A string can be a literal path or a pattern consumed by a reader.
                # Retain both interpretations; escaping must never drop glob reach.
                for input_pattern in {re.sub(r'\{[^}]*\}', '*', rooted),
                                      re.sub(r'\{[^}]*\}', '*', glob.escape(rooted))}:
                    inputs[input_pattern].add(package)
                    # A literal may be a directory later extended with join()/read_dir().
                    inputs[input_pattern.rstrip('/') + '/**'].add(package)
    while True:
        additions = 0
        for packages in inputs.values():
            readers = set().union(*(source_consumers[p] for p in packages))
            additions += len(readers - packages)
            packages.update(readers)
        if not additions:
            break
    return inputs


def matches_input(path, pattern):
    # Literal filenames may contain glob metacharacters. Also keep literal
    # directory descendants while supporting explicitly conservative glob rules.
    return (path == pattern or fnmatch.fnmatchcase(path, pattern)
            or (pattern.endswith('/**') and path.startswith(pattern[:-3] + '/')))


def input_consumers(path, inputs):
    return set().union(*(packages for pattern, packages in inputs.items()
                         if matches_input(path, pattern))) if inputs else set()


def closure(direct, graph):
    affected = set(direct)
    reasons = {}
    while True:
        new = {name for name, dependencies in graph.items() if dependencies & affected} - affected
        if not new:
            return affected, reasons
        for name in new:
            reasons[name] = sorted(graph[name] & affected)
        affected.update(new)


def edge_decisions(graph, affected, direct):
    """Binary decisions over declared input/dependent edges, with witnesses.

These are CPU dependency edges, not a claim that every dynamic model execution path
has been discovered. Native obligations remain a separate explicit plan section.
"""
    decisions = []
    for package in sorted(graph):
        decisions.append({'from': 'changed-inputs', 'to': package, 'affected': package in direct,
                          'reason': 'Changed declared input' if package in direct else
                          'No changed declared input directly belongs to this package'})
        for dependency in sorted(graph[package]):
            decisions.append({'from': dependency, 'to': package, 'affected': dependency in affected,
                              'reason': 'Affected dependency reaches this consumer' if dependency in affected else
                              'Dependency has unchanged declared inputs and no affected predecessor'})
    return decisions


def full(reason, changed=()):
    return {'schema': 'memra-validation-plan-v1', 'mode': 'full', 'reason': reason,
            'changed': list(changed), 'packages': [], 'direct_packages': [], 'dependency_reasons': {},
            'jobs': dict.fromkeys(JOBS, True), 'requires_cuda': True,
            'cpu_contracts': [{'id': name, **c} for name, c in TOOL_CONTRACTS.items() if c.get('required')],
            'native': {'scope': 'full', 'requirements': [reason],
            'qualification': False}, 'omitted': {}}


def native_scope(paths, native_requirements, packages):
    if not packages:
        return {'scope': 'harness' if native_requirements else 'none',
                'requirements': sorted(native_requirements), 'qualification': False}
    if any(p.endswith(('.cu', '.cuh', '.h', '.cpp', '.c')) or '/build.rs' in p or
           p in ('Cargo.toml', 'Cargo.lock', 'rust-toolchain.toml') for p in paths):
        scope, requirements = 'full', ['Shared native/build input: full applicable target battery and affected model gates']
    elif any(p.startswith(('crates/memra-engine/', 'crates/memra-profile/', 'crates/memra-kv/', 'crates/memra-runtime/',
                           'crates/memra-quant/', 'crates/memra-spec/', 'crates/memra-parallel/', 'crates/memra-gguf/', 'crates/memra-reference/')) for p in paths):
        scope, requirements = 'native-impact', ['Use operation/model reach plus kernel, checkpoint, cache, spec and topology gates for the changed program; unknown reach expands to full']
    elif any(p.startswith('crates/memra-sampling/') for p in paths):
        scope, requirements = 'sampling', ['CPU sampler oracle and native target-distribution checks on affected plain/graph/spec routes, including vendor-default serving and cache reuse']
    elif any(p.startswith(('crates/memra-server/', 'crates/memra-admit/', 'crates/memra-toolcall/', 'crates/memra-5090/', 'crates/memra-6k/', 'crates/memra-spark/')) for p in paths):
        scope, requirements = 'serving', ['Affected API/admission/usage/stream/cancel/cache cells on a pinned real model; scheduler or model-route changes include every reachable route']
    elif any(p.startswith(('crates/memra-tokenizer/', 'crates/memra-vocab/')) for p in paths):
        scope, requirements = 'tokenizer', ['Artifact tokenizer/template parity, FR-Spec trim tables, constrained grammars, and served request goldens for affected families']
    elif any(p.startswith('crates/memra-cli/') for p in paths):
        scope, requirements = 'qualification-tooling', ['CPU oracle/record/refusal contracts; exercise any changed native collector on its exact model and target without promoting support from mocks']
    else:
        scope, requirements = 'native-impact', ['Determine downstream behavioral reach before native qualification; do not infer independence from a package name']
    return {'scope': scope, 'requirements': requirements + sorted(native_requirements), 'qualification': False}


def native_probe_inputs(tree):
    inputs = defaultdict(set)
    paths = set(tree.paths('tools/fast-gate'))
    for registry in ('tools/fast-gate/models.tsv', 'tools/fast-gate/accept-cells.tsv'):
        if registry not in paths:
            continue
        for line in tree.read(registry).splitlines():
            if not line.strip() or line.lstrip().startswith('#'):
                continue
            probe = line.split('\t', 1)[0]
            for path in re.findall(r'(?:research|probe)/[^\s\x22\x27;]+', line):
                inputs[path].add(registry + ':' + probe)
    return inputs


def boundary_contract_inputs(tree, *, missing_ok=False, index_metadata=True):
    """Admit exact regular inputs without following a symlink or opening a FIFO."""
    inputs = TOOL_CONTRACTS['public-boundary']['inputs']
    checked = set(inputs)
    for name in inputs:
        checked.update(str(p) for p in PurePosixPath(name).parents if str(p) != '.')
    if isinstance(tree, LocalTree):
        for name in inputs:
            current = tree.repo
            for part in PurePosixPath(name).parts:
                current = current / part
                try:
                    mode = current.lstat().st_mode
                except FileNotFoundError:
                    if missing_ok:
                        break
                    raise Refused('public-boundary input is missing: ' + name)
                expected = stat.S_ISREG if current == tree.repo / name else stat.S_ISDIR
                if not expected(mode):
                    raise Refused('public-boundary input has unsafe type: ' + name)
        if index_metadata:
            rows = git(tree.repo, '--literal-pathspecs', 'ls-files', '--stage', '-z',
                       '--', *sorted(checked))
            for row in rows.split(b'\0'):
                if not row:
                    continue
                metadata, path = row.split(b'\t', 1)
                name = path.decode()
                if name in checked and (name not in inputs or
                        metadata.split()[0] not in (b'100644', b'100755') or
                        metadata.split()[2] != b'0'):
                    raise Refused('public-boundary input has unsafe index metadata: ' + name)
        return
    if tree.symlinks_exact(checked):
        raise Refused('public-boundary input contains a symlink')
    rows = git(tree.repo, '--literal-pathspecs', 'ls-tree', '-z', tree.ref, '--', *sorted(checked))
    regular = set()
    for row in rows.split(b'\0'):
        if row:
            metadata, path = row.split(b'\t', 1)
            name = path.decode()
            mode = metadata.split()[0]
            if name in inputs:
                if mode not in (b'100644', b'100755'):
                    raise Refused('public-boundary input has unsafe type: ' + name)
                regular.add(name)
            elif name in checked and mode != b'040000':
                raise Refused('public-boundary ancestor has unsafe type: ' + name)
    if not missing_ok and set(inputs) - regular:
        raise Refused('public-boundary input is missing: ' + sorted(set(inputs) - regular)[0])


# License texts and notices are read by people and by packaging, never by a compiler or a test.
_LICENSE_TEXT = re.compile(r'(?:^|/)(?:LICENSE[^/]*|NOTICE)$|^CITATION\.cff$')


def _manifest_license_only(path, base_tree, head_tree):
    """Whether a Cargo manifest edit changes nothing but its license metadata."""
    if not (path == 'Cargo.toml' or path.endswith('/Cargo.toml')):
        return False
    try:
        old, new = tomllib.loads(base_tree.read(path)), tomllib.loads(head_tree.read(path))
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        return False
    if old == new:
        return False  # nothing changed in the parsed manifest: not a license edit
    for document in (old, new):
        for table in (document.get('package', {}), document.get('workspace', {}).get('package', {})):
            if isinstance(table, dict):
                table.pop('license', None)
                table.pop('license-file', None)
    return old == new


def make_plan(paths, base_tree, head_tree):
    paths = sorted(set(paths))
    if not paths:
        return full('empty or unavailable change set')
    for path in paths:
        if PurePosixPath(path).is_absolute() or '..' in PurePosixPath(path).parts or any(c in path for c in '\n\r\t\0'):
            return full('noncanonical changed path')
    # The shared admission implementation reaches all standing floor callers.
    # Input closure does not narrow its existing complete validation selection.
    if any(path in ('tools/unittest-floor.sh', 'tools/unittest_floor.py') for path in paths):
        return full('shared unittest admission implementation changed', paths)
    try:
        support_data, support_sources, source_reader_active = set(), set(), False
        for tree in (base_tree, head_tree):
            sources = support_record_source_inputs(tree)
            support_sources.update(sources['inputs'])
            source_reader_active = source_reader_active or sources['active']
            support_record_receipt_copy_inputs(tree)
            resolved = support_record_data_inputs(tree)
            support_data.update(resolved['required'])
            support_data.update(resolved['optional'])
        base_graph, base_owners = workspace(base_tree)
        graph, owners = workspace(head_tree)
        if graph != base_graph or owners != base_owners:
            return full('workspace dependency or membership changed', paths)
        # A license change builds and tests nothing: drop license-only manifest edits here.
        metadata_only = {p for p in paths if _manifest_license_only(p, base_tree, head_tree)}
        workflow_path = '.github/workflows/ci.yml'
        workflow_contracts = (workflow_cpu_additions(base_tree, head_tree)
                              if workflow_path in paths else set())
        if any(p not in metadata_only and (p in ('Cargo.toml', 'Cargo.lock', 'rust-toolchain.toml') or
               p.startswith('.cargo/') or (p.startswith('.github/')
               and not p.startswith('.github/ISSUE_TEMPLATE/')
               and not (p == workflow_path and workflow_contracts))
               or p.endswith(('/Cargo.toml', '/build.rs')))
               for p in paths):
            return full('compiler/build/workflow/dependency input changed', paths)
        code_views = (_RustCodeViews() if all(
            type(tree) is Tree and type(tree.ref) is str
            and re.fullmatch(r"[0-9a-f]{40}", tree.ref)
            for tree in (base_tree, head_tree)) else None)
        includes = included_inputs(head_tree, owners, code_views=code_views)
        for path, packages in included_inputs(base_tree, base_owners, code_views=code_views).items():
            includes[path].update(packages)
        direct, contracts, native_requirements = set(), set(workflow_contracts), set()
        contract_paths = set(base_tree.paths('tools')) | set(head_tree.paths('tools'))
        probe_inputs = native_probe_inputs(head_tree)
        for pattern, probes in native_probe_inputs(base_tree).items():
            probe_inputs[pattern].update(probes)
        for path in paths:
            source_input = path in support_sources or (source_reader_active and _SUPPORT_DATA.reads_source_doc(path))
            if path in support_data or source_input:
                contracts.add('support-records')
                native_requirements.update(TOOL_CONTRACTS['support-records']['native'])
            for pattern, probes in probe_inputs.items():
                if matches_input(path, pattern):
                    native_requirements.add('Changed native probe input ' + path + ': rerun pinned assertions for ' + ', '.join(sorted(probes)))
            package = owner(path, owners)
            consumers = input_consumers(path, includes)
            if path in metadata_only or (_LICENSE_TEXT.search(path) and not consumers):
                continue
            if package:
                direct.add(package)
            direct.update(consumers)
            matches = [name for name, c in TOOL_CONTRACTS.items() if not c.get('workflow_only')
                       and path in c['inputs']
                       and ('presence' not in c or any(p in contract_paths for p in c['presence']))]
            # Resolve ownership first. Only this boundary contract is additive
            # to a package/include collision; other tool contracts retain their policy.
            if (package or consumers) and 'public-boundary' not in matches:
                continue
            if 'public-boundary' in matches:
                boundary_contract_inputs(base_tree, missing_ok=True)
                boundary_contract_inputs(head_tree)
            if matches:
                contracts.update(matches)
                for name in matches:
                    native_requirements.update(TOOL_CONTRACTS[name]['native'])
                continue
            if path == workflow_path and workflow_contracts:
                continue
            if path in support_data or source_input:
                continue
            # Receipt data is not a compiler input unless a declared include, generated
            # input, or runtime fixture reader reaches it. Standalone research programs
            # retain their own experiment requirements, not an unrelated engine build.
            if path.startswith('research/'):
                if Path(path).suffix in ('.rs', '.cu', '.cuh', '.cpp', '.c', '.py', '.sh'):
                    native_requirements.add('Execute the changed standalone research probe and its controls: ' + path)
                continue
            if path.endswith('.md') and not path.startswith('crates/'):
                continue
            if path in ('LICENSE', 'LICENSE-APACHE', 'LICENSE-MIT') or path.startswith('.github/ISSUE_TEMPLATE/'):
                continue
            return full('unmodelled input: ' + path, paths)
        if workflow_contracts and (direct or native_requirements):
            return full('CPU workflow addition also reaches compiled or native inputs', paths)
        affected, dependency_reasons = closure(direct, graph)
        jobs = {
            'build': bool(affected), 'clippy': bool(affected),
            'server': bool(affected & {'memra-server', 'memra-5090', 'memra-6k', 'memra-spark'}),
            'engine': 'memra-engine' in affected,
            'portable': bool(affected & PORTABLE), 'core': bool(affected & CORE),
            'lanes': 'memra-lanes' in affected, 'arch': bool(affected & NATIVE),
            'publish': bool(affected - {'memra-probe'}),
        }
        return {'schema': 'memra-validation-plan-v1', 'mode': 'scoped',
                'reason': 'dependency closure plus declared input contracts', 'changed': paths,
                'direct_packages': sorted(direct), 'packages': sorted(affected),
                'dependency_reasons': dependency_reasons, 'jobs': jobs,
                'edge_decisions': edge_decisions(graph, affected, direct),
                'requires_cuda': bool(affected & NATIVE),
                'cpu_contracts': [{'id': name, **TOOL_CONTRACTS[name]} for name in sorted(contracts)],
                'native': native_scope(paths, native_requirements, affected),
                'omitted': {job: 'No changed package or reverse dependency reaches this execution component'
                            for job, selected in jobs.items() if not selected}}
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        return full('dependency/input analysis unavailable: ' + str(error), paths)


def event_plan(repo, event, pr_base, before, head):
    try:
        if event not in ('pull_request', 'push'):
            return full('unrecognized event')
        base = pr_base if event == 'pull_request' else before
        if not base or not head or base == '0' * 40:
            return full('missing event base/head')
        # Freeze moving branch names once. Every later diff/read must see the same tree.
        base = git(repo, 'rev-parse', '--verify', base + '^{commit}').decode().strip()
        head = git(repo, 'rev-parse', '--verify', head + '^{commit}').decode().strip()
        if event == 'pull_request':
            base = git(repo, 'merge-base', base, head).decode().strip()
        paths = [p.decode() for p in git(repo, 'diff', '--no-ext-diff', '--no-renames',
                                        '--name-only', '-z', base, head, '--').split(b'\0') if p]
        plan = make_plan(paths, Tree(repo, base), Tree(repo, head))
        preserve_contract_obligations(plan, Tree(repo, base), Tree(repo, head))
        plan.update(base=base, head=head)
        return plan
    except (OSError, UnicodeError, subprocess.SubprocessError) as error:
        return full('Git change set unavailable: ' + str(error))


def local_plan(repo, base):
    try:
        git(repo, 'rev-parse', '--verify', base + '^{commit}')
        paths = set()
        for args in [('diff', '--no-ext-diff', '--no-renames', '--name-only', '-z', base, '--'),
                     ('ls-files', '--others', '--exclude-standard', '-z')]:
            paths.update(x.decode() for x in git(repo, *args).split(b'\0') if x)
        masked = [x for x in git(repo, 'ls-files', '-v', '-z').split(b'\0')
                  if x and (x[:1].islower() or x[:1] == b'S')]
        if masked:
            return full('index-masked inputs prevent a scoped decision', sorted(paths))
        ignored = git(repo, 'ls-files', '--others', '--ignored', '--exclude-standard', '-z',
                      '--', '.cargo', '.github', 'crates', 'tools').split(b'\0')
        if any(x and not (b'/__pycache__/' in x and x.endswith(b'.pyc')) for x in ignored):
            return full('ignored build/test inputs prevent a scoped decision', sorted(paths))
        plan = make_plan(paths, Tree(repo, base), LocalTree(repo))
        preserve_contract_obligations(plan, Tree(repo, base), LocalTree(repo))
        plan.update(base=base, head='WORKTREE', qualification=False)
        return plan
    except (OSError, UnicodeError, subprocess.SubprocessError) as error:
        return full('local change set unavailable: ' + str(error))


def preserve_contract_obligations(plan, before, after):
    if plan['mode'] != 'full':
        return
    existing = {c['id'] for c in plan['cpu_contracts']}
    paths = set(before.paths('tools', 'research', 'docs')) | set(after.paths('tools', 'research', 'docs'))
    for name, contract in TOOL_CONTRACTS.items():
        if (not contract.get('workflow_only') and name not in existing
                and any(p in paths for p in contract.get('presence', contract['inputs']))):
            plan['cpu_contracts'].append({'id': name, **contract})


def emit(plan):
    print('code=' + str(any(plan['jobs'].values())).lower())
    print('reason=' + plan['reason'].replace('\n', ' ')[:500])
    for name in JOBS:
        print(name + '=' + str(plan['jobs'][name]).lower())
    print('packages=' + ','.join(plan['packages']))
    print('requires_cuda=' + str(plan['requires_cuda']).lower())
    print('mode=' + plan['mode'])
    print('contracts=' + (','.join(item['id'] for item in plan['cpu_contracts']) or 'none'))


def cargo_packages(value, root):
    # Empty/malformed/missing output expands to workspace, never a command injection or skip.
    if not value:
        return ['--workspace']
    names = value.split(',')
    known = {tomllib.loads(read_local_input(root, p.relative_to(root).as_posix()))['package']['name']
             for p in (root / 'crates').glob('*/Cargo.toml')}
    if len(names) != len(set(names)) or any(not re.fullmatch(r'memra-[a-z0-9-]+', n) or n not in known for n in names):
        return ['--workspace']
    return [arg for n in sorted(names) for arg in ('-p', n)]


def publish_packages(value, root):
    selected = cargo_packages(value, root)
    if selected == ['--workspace']:
        return ['--workspace', '--exclude', 'memra-probe']
    # Package verification must include workspace dependencies, not silently resolve an
    # older published dependency with the same version as current source.
    graph, _ = workspace(LocalTree(root))
    names = set(value.split(','))
    while True:
        dependencies = set().union(*(graph[n] for n in names)) - names
        if not dependencies:
            break
        names.update(dependencies)
    return [arg for n in sorted(names - {'memra-probe'}) for arg in ('-p', n)]


def cpu_contract_names(root, selected):
    # A successful classifier explicitly distinguishes no affected contracts from
    # missing/failed selection, which must still run all available contracts.
    names = selected.split(',') if selected and selected != 'none' else []
    if names and (len(set(names)) != len(names) or any(n not in TOOL_CONTRACTS for n in names)):
        raise Refused('unknown or duplicated CPU contract')
    available = [n for n, c in TOOL_CONTRACTS.items() if not c.get('workflow_only')
                 and (c.get('required') or any((root / p).exists()
                      for p in c.get('presence', c['inputs'])))]
    for name in names or (available if selected != 'none' else []):
        if not all((root / p).is_file() for p in TOOL_CONTRACTS[name]['inputs']):
            raise Refused('selected contract input is missing: ' + name)
    data = support_record_data_inputs(root, directory=True, allow_unknown_reader=True)
    if selected == 'none' and data is not None:
        return []
    if data is None:
        # Planning expands unknown readers. Execution also expands stale subsets,
        # then runs the real census without trusting the unsupported data graph.
        names = available
    else:
        names = names or available
    for name in names:
        if name == 'public-boundary':
            boundary_contract_inputs(LocalTree(root), index_metadata=False)
        if not all((root / p).is_file() for p in TOOL_CONTRACTS[name]['inputs']):
            raise Refused('selected contract input is missing: ' + name)
        if name == 'support-records' and data is not None:
            for path in data['required']:
                if not (root / path).is_file():
                    raise Refused('selected contract input is missing: support-records: ' + path)
    # These plan labels are executed by their existing mandatory gates steps.
    # Keep their selected-input preflight, without invoking the suite twice.
    return [name for name in names if not TOOL_CONTRACTS[name].get('workflow_only')]


def run_cpu_contract(contract, root):
    requirements = contract.get('python_requirements')
    if not requirements:
        subprocess.run(contract['cpu'], cwd=root, check=True)
        return
    # Keep third-party test dependencies out of the caller's Python environment.
    # Cleanup also happens when installation or the actual test command fails.
    with tempfile.TemporaryDirectory(prefix='memra-validation-python-') as directory:
        subprocess.run([sys.executable, '-m', 'venv', directory], check=True)
        python = str(Path(directory) / 'bin/python')
        subprocess.run([python, '-m', 'pip', 'install', '--disable-pip-version-check',
                        '-r', str(root / requirements)], check=True)
        env = dict(os.environ, PATH=str(Path(directory) / 'bin') + os.pathsep + os.environ.get('PATH', ''),
                   OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        subprocess.run(contract['cpu'], cwd=root, env=env, check=True)


def scoped_bin_targets(value, root):
    packages = cargo_packages(value, root)
    if packages == ['--workspace']:
        return ['--workspace', '--bins']
    try:
        metadata = json.loads(subprocess.check_output(
            ['cargo', 'metadata', '--no-deps', '--format-version', '1', '--offline', '--locked'],
            cwd=root, stderr=subprocess.PIPE))
        selected = set(value.split(','))
        found = {p['name'] for p in metadata['packages'] if p['name'] in selected}
        if found != selected:
            raise Refused('selected package missing from Cargo metadata')
        bins = sorted({t['name'] for p in metadata['packages'] if p['name'] in selected
                       for t in p['targets'] if t['kind'] == ['bin']})
        if not bins:
            return ['--workspace', '--bins']
        # Keep workspace feature unification while filtering the actual binary targets.
        return ['--workspace', *[arg for name in bins for arg in ('--bin', name)]]
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return ['--workspace', '--bins']


def feature_compatible(packages, root, *, development):
    """Refuse package narrowing if it changes or ambiguously splits feature programs."""
    if packages == ['--workspace']:
        return False, 'whole workspace selected'
    def features(selection):
        output = subprocess.check_output(
            ['cargo', 'tree', '--locked', '--offline', '--prefix', 'none', '--format', '{p}|{f}',
             '--no-dedupe', '-e', 'normal,build,dev' if development else 'normal,build', *selection],
            cwd=root, stderr=subprocess.PIPE).decode()
        rows = defaultdict(set)
        for line in output.splitlines():
            if '|' in line:
                package, enabled = line.rsplit('|', 1)
                rows[package].add(tuple(sorted(x for x in enabled.split(',') if x)))
        if not rows:
            raise Refused('empty Cargo feature graph')
        return rows
    try:
        baseline, selected = features(['--workspace']), features(packages)
        differences = [p for p, values in selected.items()
                       if len(values) != 1 or baseline.get(p) != values]
        if differences:
            return False, 'feature programs differ: ' + ', '.join(sorted(differences))
        return True, 'resolved dependency feature programs match workspace'
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        return False, 'feature graph unavailable: ' + str(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    ci = commands.add_parser('ci')
    ci.add_argument('event', nargs='?', default='')
    ci.add_argument('pr_base', nargs='?', default='')
    ci.add_argument('before', nargs='?', default='')
    ci.add_argument('head', nargs='?', default='')
    ci.add_argument('repo', nargs='?', type=Path, default=ROOT)
    ci.add_argument('--json', action='store_true')
    local = commands.add_parser('local')
    local.add_argument('--repo', type=Path, default=ROOT)
    local.add_argument('--base', default='origin/main')
    census = commands.add_parser('census')
    census.add_argument('ref'); census.add_argument('repo', nargs='?', type=Path, default=ROOT)
    cargo = commands.add_parser('cargo')
    cargo.add_argument('action', choices=['build', 'clippy', 'publish'])
    cargo.add_argument('--packages', default=os.environ.get('CI_VALIDATION_PACKAGES', ''))
    cargo.add_argument('--dry-command', action='store_true')
    contracts = commands.add_parser('contracts')
    contracts.add_argument('--selected', default=os.environ.get('CI_VALIDATION_CONTRACTS', ''))
    commands.add_parser('check-registry')
    args = parser.parse_args()
    if args.command == 'check-registry':
        graph, _ = workspace(LocalTree(ROOT))
        known = CORE | PORTABLE | NATIVE | {'memra-lanes', 'memra-runtime'}
        missing = set(graph) - known
        if missing:
            raise Refused('workspace packages need an explicit CI execution component: ' + ', '.join(sorted(missing)))
        print('Validation registry covers all ' + str(len(graph)) + ' workspace packages')
    elif args.command == 'contracts':
        names = cpu_contract_names(ROOT, args.selected)
        for name in names:
            contract = TOOL_CONTRACTS[name]
            print('CPU contract: ' + name, flush=True)
            run_cpu_contract(contract, ROOT)
    elif args.command == 'local':
        print(json.dumps(local_plan(args.repo, args.base), indent=2))
    elif args.command == 'ci':
        plan = event_plan(args.repo, args.event, args.pr_base, args.before, args.head)
        if args.json:
            print(json.dumps(plan, indent=2))
        else:
            emit(plan)
    elif args.command == 'census':
        try:
            tree = Tree(args.repo, args.ref)
            owners = {p.rsplit('/', 1)[0]: p.split('/')[1] for p in tree.paths('crates') if p.endswith('/Cargo.toml')}
            print('\n'.join(sorted(p for p in included_inputs(tree, owners) if p.startswith('research/'))))
        except (OSError, ValueError, KeyError, subprocess.SubprocessError):
            print('?')
    else:
        packages = cargo_packages(args.packages, ROOT)
        if args.action == 'build':
            cmd = ['cargo', 'build', '--release', *scoped_bin_targets(args.packages, ROOT)]
        elif args.action == 'clippy':
            compatible, reason = feature_compatible(packages, ROOT, development=True)
            if not compatible:
                packages = ['--workspace']
            print('Clippy scope: ' + reason, file=sys.stderr)
            cmd = ['cargo', 'clippy', '--release', '--all-targets', *packages, '--', '-D', 'warnings']
        else:
            packages = publish_packages(args.packages, ROOT)
            if not packages:
                raise Refused('no publishable selected package')
            compatible, reason = feature_compatible(packages, ROOT, development=False)
            if not compatible:
                packages = ['--workspace', '--exclude', 'memra-probe']
            print('Package scope: ' + reason, file=sys.stderr)
            cmd = ['cargo', 'publish', *packages, '--locked', '--dry-run']
        print(json.dumps(cmd), flush=True)
        if not args.dry_command:
            return subprocess.call(cmd, cwd=ROOT)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
