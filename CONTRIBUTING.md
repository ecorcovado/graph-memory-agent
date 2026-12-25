# Contributing to GraphMemory Agent

Thank you for your interest in contributing to **GraphMemory Agent**! Our goal is to make offline, citation-verified IT and OT/ICS incident triage practical on small local models without leaking sensitive telemetry to cloud APIs.

---

## Core Design Guardrails

Every contribution should preserve three non-negotiable forensic principles:
1. **100% Offline & Air-Gap Safe:** Never add outbound cloud LLM/API calls or telemetry beacons. Inference runs strictly against a local Ollama endpoint (or deterministic offline mocks in tests).
2. **Fail-Closed Provenance:** Every extracted graph edge and final assertion must trace back to an explicit source file SHA-256 digest and per-record identifier (`source_id#record_index`). Missing or degraded telemetry must resolve to `INSUFFICIENT EVIDENCE`, never guessed links.
3. **Bounded 4K Context Discipline:** Prompts assembled via `core/budget_manager.py` must stay within `PromptBudgetManager.MAX_PROMPT_BUDGET` so 7B models on consumer GPUs/CPUs remain reliable.

---

## Local Development Setup

```bash
git clone https://github.com/ecorcovado/graph-memory-agent.git
cd graph-memory-agent
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### Running the Offline Test Suite (No Ollama Required)

All unit tests use deterministic mock clients and structured fixtures, so they run in seconds without a live LLM:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## High-Impact Ways to Contribute

### 1. Add a New Telemetry Log Adapter (`core/adapters/`)
We welcome deterministic parsers for common enterprise and industrial security formats, such as:
- **Industrial / OT:** Modbus/TCP (`pymodbus` / Zeek ICSNPP), DNP3, OPC-UA audit logs, Siemens S7comm, Historian alerts.
- **Endpoint & Network:** Linux `auditd` / `auth.log`, Suricata `eve.json`, Windows PowerShell Script Block Logging (Event ID `4104`), Firewall syslog (FortiGate / Palo Alto / OPNsense).

**Checklist for a new adapter:**
1. Subclass `BaseLogAdapter` in `core/adapters/` and normalize records into `NormalizedEvent`.
2. Register format detection rules in `core/adapters/format_detector.py`.
3. Map relationships exclusively to the approved `ForensicRelation` tiers in `core/graph_builder.py` (respecting `BLOCKED` vs `ALLOWED` edge semantics).
4. Add offline positive + negative unit tests in `tests/test_components.py`.

### 2. Contribute Realistic IT-to-OT Case Bundles (`examples/`)
Self-contained multi-hop incident scenarios (especially Purdue Model Level 4 → Level 0 traversal, DMZ-halted negative controls, or false-positive noisy baselines) help benchmark small local models:
1. Create a folder under `examples/<scenario_name>/` with a `case_manifest.json` and sanitized telemetry files.
2. Ensure zero real customer/employer IPs, hostnames, credentials, or PII appear anywhere in fixtures.
3. Verify loading cleanly via `CaseLoader("examples/<scenario_name>").load_case()`.

### 3. Improve Small-Model Graph Traversal & Reporting
- Token-efficiency improvements in `core/budget_manager.py` and `core/agent.py`.
- Accessibility, filtering, or export improvements in `core/reporter.py` (ensuring all rendered strings remain strictly HTML-escaped against log-injection XSS).

---

## Pull Request Checklist

- [ ] `python -m unittest discover -s tests -p "test_*.py"` passes completely offline.
- [ ] New adapters or reasoning changes include both a **positive test** and a **fail-closed negative control test**.
- [ ] No external network dependencies or heavy ML frameworks added (`networkx` + Python standard library preferred).
