"""Historical adapters preserve frozen code and enforce isolated prediction inputs."""
import ast
import csv
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hpo import nested_historical as historical
from harf_runtime.constants import OIL_TARGETS


@pytest.mark.parametrize("model", historical.ROOTS)
def test_defaults_preserve_source_ast_and_specs(model):
    source, _ = historical._source(model)
    params = historical.defaults(model)
    assert set(params) == set(historical.space(model))
    assert ast.dump(ast.parse(source)) == ast.dump(ast.parse(historical.render(model, params)))
    assert historical.provenance(model)["historical_architecture"] is True
    for name, spec in historical.space(model).items():
        alternative = spec["choices"][0] if spec["kind"] == "cat" else spec["low"]
        compile(historical.render(model, {**params, name: alternative}), model, "exec")


def test_historical_source_mutation_rejected(tmp_path, monkeypatch):
    model = "252ba364"
    (tmp_path / "source_solution.py").write_text("changed = True")
    (tmp_path / "node.json").write_text('{"source_sha256": "incorrect"}')
    monkeypatch.setitem(historical.ROOTS, model, tmp_path)
    with pytest.raises(ValueError, match="hash mismatch"):
        historical.defaults(model)


def test_predict_uses_requested_split_gpu_and_validates_rows(tmp_path, monkeypatch):
    split = tmp_path / "split"
    split.mkdir()
    (split / "df.csv").write_text("dt\n2022-01-03\n")
    (split / "fold_table.csv").write_text("origin_dt,origin_idx\n2022-01-03,0\n")
    output = tmp_path / "trial"
    def fake_run(cmd, *, cwd, env, **kwargs):
        assert env["HARF_INPUT_DIR"] == str(split)
        assert env["CUDA_VISIBLE_DEVICES"] == "1"
        assert env["PYTHONHASHSEED"] == "7"
        assert cwd == output
        with Path(env["HARF_OUT_SUBMISSION"]).open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(["origin_date", "target", "horizon", "pred_price"])
            writer.writerows(("2022-01-03", target, h, 50) for target in OIL_TARGETS for h in range(1, 5))
    monkeypatch.setattr(historical.subprocess, "run", fake_run)
    params = historical.defaults("252ba364_slim")
    assert historical.predict("252ba364_slim", params, 7, split, output, 1) == output / "submission.csv"
    with pytest.raises(FileExistsError):
        historical.predict("252ba364_slim", params, 7, split, output, 1)
