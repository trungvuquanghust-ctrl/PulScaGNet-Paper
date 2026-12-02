"""Verify the documented DilatedTCN-ResNet18 settings against the experiment code."""
import ast
import hashlib
from pathlib import Path
import tomllib

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "pulscagnet"
BACKEND = RUNTIME / "core" / "paired_backbones"


def assignment(path, name):
    for statement in ast.parse(path.read_text()).body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name
            for target in statement.targets
        ):
            return statement.value
    raise ValueError(f"Missing {name} in {path.name}")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    with (ROOT / "configs" / "training_config.toml").open("rb") as stream:
        config = tomllib.load(stream)

    training = config["training"]
    model = BACKEND / "training_core.py"
    recipes = assignment(model, "HPARAMS")
    recipe = next(value for key, value in zip(recipes.keys, recipes.values)
                  if ast.literal_eval(key) == "DilatedTCN-ResNet18")
    locked = {kw.arg: ast.literal_eval(kw.value) for kw in recipe.keywords}
    keys = {
        "optimizer": "optimizer", "lr": "learning_rate",
        "weight_decay": "weight_decay", "dropout": "dropout",
        "batch_size": "batch_size",
        "branch_lr_multiplier": "learning_rate_multiplier_2d",
    }
    for source_key, config_key in keys.items():
        if locked[source_key] != training[config_key]:
            raise ValueError(f"Training setting drift: {config_key}")

    train = BACKEND / "train_runner.py"
    for name, expected in ast.literal_eval(assignment(train, "PINS")).items():
        if digest(BACKEND / name) != expected:
            raise ValueError(f"Source hash mismatch: {name}")
    for call in ast.walk(ast.parse(train.read_text())):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
            if call.func.attr == "fit_gate_logistic":
                if ast.literal_eval(call.args[3]) != config["fusion"]["logistic_c"]:
                    raise ValueError("Fusion G27 C differs")
                break
    else:
        raise ValueError("Missing G27 fitting call")
    if tuple(config["experiment"]["seeds"]) != ast.literal_eval(assignment(train, "SEEDS")):
        raise ValueError("Seed list differs")

    registry = ast.literal_eval(assignment(RUNTIME / "train.py", "MODELS"))
    outputs = ast.literal_eval(assignment(RUNTIME / "test_runner.py", "MODEL_DIRS"))
    if registry.keys() != outputs.keys() or len(registry) != 7:
        raise ValueError("Train and Test model registries differ")
    print("DilatedTCN-ResNet18 settings, source pins and seven model registrations verified.")


if __name__ == "__main__":
    main()
