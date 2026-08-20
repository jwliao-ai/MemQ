from pathlib import Path

import textgrad
from textgrad import Variable
from textgrad.autograd import FormattedLLMCall
from textgrad.engine import EngineLM
from textgrad.optimizer import TGD


class FakeEngine(EngineLM):
    model_string = "fake-official-textgrad"

    def generate(self, prompt, system_prompt=None, **kwargs):
        if system_prompt and "<IMPROVED_VARIABLE>" in system_prompt:
            return "<IMPROVED_VARIABLE>new criterion</IMPROVED_VARIABLE>"
        return "textual feedback"

    def __call__(self, prompt, system_prompt=None, **kwargs):
        return self.generate(prompt, system_prompt=system_prompt, **kwargs)


module_path = Path(textgrad.__file__).resolve()
assert "site-packages" in str(module_path), module_path
assert textgrad.__version__ == "0.1.8"

engine = FakeEngine()
criterion = Variable("old criterion", requires_grad=True, role_description="criterion")
call = FormattedLLMCall(
    engine=engine,
    format_string="Criterion: {criterion}\nSignal: {signal}",
    fields={"criterion": None, "signal": None},
    system_prompt=Variable("evaluate", requires_grad=False, role_description="system"),
)
result = call(
    inputs={
        "criterion": criterion,
        "signal": Variable("observed error", requires_grad=False, role_description="signal"),
    },
    response_role_description="TD feedback",
)
result.backward(engine)
assert criterion.gradients
TGD(parameters=[criterion], engine=engine).step()
assert criterion.value == "new criterion"
print(f"official_textgrad_ok path={module_path} version={textgrad.__version__}")
