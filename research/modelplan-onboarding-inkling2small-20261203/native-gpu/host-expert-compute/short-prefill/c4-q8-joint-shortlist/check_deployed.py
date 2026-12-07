"""Exercise the signed, composed production request writers without loading GPU weights."""

from hashlib import sha256
import importlib.util
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace


class Checked(Exception):
    pass


def check(directory, identity):
    def digest(path):
        return sha256(path.read_bytes()).hexdigest()
    def read(path):
        return json.loads(path.read_bytes())
    assert digest(directory/"files.json") == identity
    spec = importlib.util.spec_from_file_location("combined_package",directory/"run.py")
    wrapper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wrapper)
    proof = {}

    def watch(frame, event, arg):
        source = Path(frame.f_code.co_filename)
        if event != "return" or frame.f_code.co_name != "<module>" or source.name != "focused_serving.py" or source.parent.name != "runtime":
            return
        if "clients_for" not in frame.f_globals:
            return
        runtime = source.parent
        assert digest(source) == digest(directory/"focused_serving.py")
        assert digest(runtime/"heldout_http.py") == digest(directory/"heldout_http.py")
        assert digest(runtime/"visit-retention.native") == read(directory/"cache-build.json")["binary_sha256"]
        pinned = directory.parent / f"memra-mel-c4-q8-pinned-retained-{wrapper.PINNED[:16]}"
        assert digest(runtime/"pinned_trial.py") == digest(pinned/"focused_serving.py")
        shadow = StringIO()
        native = SimpleNamespace(proc=SimpleNamespace(pid=0, stdout=None),stdin=shadow)
        rules = read(runtime/"eight-projections.json")["rules"]
        clients = frame.f_globals["clients_for"](native,rules)
        for i, (arm,client) in enumerate(clients.items()):
            req = {"decode_sessions":[[0,123],[1,456],[2,101],[3,99]]}
            client.stdin.write(json.dumps(req))
            sent = json.loads(shadow.getvalue().splitlines()[-1])
            assert sent["decode_sessions"] == req["decode_sessions"]
            assert sent["expert_schedule"] == ("decayed_visit_retained_wave" if i == 2 else "visit_retained_wave")
            assert sent["expert_wave_transfer"] == "overlap_gather_grouped_retained" and not sent["segmented_uploads"]
            assert sent["joint_q8_attention"] is True and sent["router_shortlist"] is (i>0)
            expected = rules["eight"]
            assert sent["small_bf16_projections"] == [[r[k] for k in ("rows","inputs","outputs","method")] for r in expected]
            prompt = {"tokens":[1,2,3], "max_tokens":1, "append":False}
            client.stdin.write(json.dumps(prompt))
            assert json.loads(shadow.getvalue().splitlines()[-1]) == prompt
        proof.update(package_sha256=identity, composed_manifest_sha256=digest(runtime/"files.json"),
                     native_sha256=digest(runtime/"visit-retention.native"), driver_sha256=digest(source), http_sha256=digest(runtime/"heldout_http.py"),
                     verified_wire_arms=list(clients), verified_prompt_requests=3)
        raise Checked

    try:
        with tempfile.TemporaryDirectory() as out:
            sys.setprofile(watch)
            wrapper.main(identity,Path(out))
    except Checked:
        pass
    finally:
        sys.setprofile(None)
    assert proof
    return proof


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1]),sys.argv[2]),indent=2))
