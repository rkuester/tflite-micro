---
# This markdown file is the source of truth for this tutorial. The paired
# model_editor_tutorial.ipynb is generated from it, because Google Colab can
# only open .ipynb files. After editing this file, regenerate the notebook by
# running the bazel target :model_editor_tutorial_ipynb_update and commit both
# files. The bazel test :model_editor_tutorial_ipynb_test fails if the two
# files are out of sync, and the bazel test :model_editor_tutorial_test runs
# this notebook.
#
# Notes for editors (this file is in the jupytext markdown format):
# - Code cells are ```python fenced blocks; everything else is markdown.
# - Two consecutive blank lines split adjacent markdown cells.
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
  kernelspec:
    display_name: Python 3 (ipykernel)
    language: python
    name: python3
---

# TFLM Model Editor Tutorial [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tensorflow/tflite-micro/blob/main/tensorflow/lite/micro/tools/model_editor_tutorial.ipynb)

The model editor reads, builds, and edits TensorFlow Lite (.tflite) models
from Python. Use it to build a small model for a test without a training
framework, to look inside a converted model, or to change a model's tensors
and operators after conversion.

In this tutorial you build a one-layer model from scratch and run it with the
TensorFlow Lite for Microcontrollers (TFLM) interpreter. Then you read the
model back, change its weights, change an operator, add an operator, and run
the model after each change to see its effect.


## Setup

The model editor is part of the `tflite-micro` Python package.

```python
# Install the tflite-micro package if it isn't already available in this
# notebook's environment, e.g. on the first run in Google Colab or in a
# fresh local environment.
import importlib.util
if importlib.util.find_spec("tflite_micro") is None:
    %pip install tflite-micro

import os

import numpy as np
import tflite_micro as tflm
from tflite_micro import model_editor
from tflite_micro import schema

print(f"TFLM module: {tflm.__version__}")
```


## How the Editor Represents a Model

A .tflite file is a flatbuffer. Inside it, operators refer to tensors by their
index in a tensor list, tensors refer to their data by an index in a buffer
list, and operators refer to their kind by an index in an operator code list.
Editing those indices by hand is tedious and easy to get wrong.

The model editor represents the model as a tree of Python objects instead:

- A `Model` contains one or more `Subgraph`s.
- A `Subgraph` contains `Tensor`s and `Operator`s, and lists its input and
  output tensors.
- An `Operator` lists its input and output tensors.
- A `Tensor` has a shape, a type, an optional name, and, if it is a constant,
  its data.

Operators and subgraphs refer to tensors as Python objects, not by index. When
you call `Model.build()`, the editor serializes the tree to a flatbuffer and
fills in the tensor indices, the buffer list, and the operator code list.


## Build a Model from Scratch

Build a model that computes one fully connected layer followed by a ReLU, `y =
relu(W x + b)`, for an input of 4 values and an output of 3 values.

Start with the tensors. The input and output tensors have no data; the
interpreter fills them in when the model runs. The weights and bias are
constants, so give them data as numpy arrays.

```python
weights_data = np.array(
    [
        [1.0, 0.0, 0.5, 0.0],
        [0.0, 2.0, 0.0, -2.0],
        [0.5, 0.5, 0.5, 0.5],
    ],
    dtype=np.float32,
)
bias_data = np.array([0.0, -1.0, 1.0], dtype=np.float32)

input_tensor = model_editor.Tensor(
    shape=(1, 4), dtype=schema.TensorType.FLOAT32, name="input"
)
weights = model_editor.Tensor(
    shape=(3, 4),
    dtype=schema.TensorType.FLOAT32,
    data=weights_data,
    name="weights",
)
bias = model_editor.Tensor(
    shape=(3,), dtype=schema.TensorType.FLOAT32, data=bias_data, name="bias"
)
output_tensor = model_editor.Tensor(
    shape=(1, 3), dtype=schema.TensorType.FLOAT32, name="output"
)
```


Next, create the operator. A `FULLY_CONNECTED` operator takes its input,
weights, and bias in that order. Its options are a `FullyConnectedOptionsT`
object from the TFLite schema. Here the options ask the operator to apply a
ReLU to its result.

The bias input is optional. If a model has no bias, give `None` in its place
in the input list.

```python
fully_connected = model_editor.Operator(
    opcode=schema.BuiltinOperator.FULLY_CONNECTED,
    inputs=[input_tensor, weights, bias],
    outputs=[output_tensor],
    options=schema.FullyConnectedOptionsT(
        fusedActivationFunction=schema.ActivationFunctionType.RELU
    ),
)
```


Finally, put the operator in a subgraph, put the subgraph in a model, and build
the model.

The subgraph's `inputs` and `outputs` say which tensors the caller fills in and
reads back. The other tensors need no list of their own, because `build()`
finds each tensor that an operator or the subgraph's inputs or outputs refer
to.

```python
model = model_editor.Model(
    subgraphs=[
        model_editor.Subgraph(
            inputs=[input_tensor],
            outputs=[output_tensor],
            operators=[fully_connected],
        )
    ]
)
flatbuffer = model.build()
print(f"Built a model of {len(flatbuffer)} bytes")
```


## Run the Model

Now run the model with the TFLM interpreter, and compare its output with the
same computation in numpy. Run the model again after each edit below, so put
the steps in a function.

```python
def run(flatbuffer, x):
    """Runs the model on the input x and returns the output."""
    interpreter = tflm.runtime.Interpreter.from_bytes(flatbuffer)
    interpreter.set_input(x, 0)
    interpreter.invoke()
    return interpreter.get_output(0)


x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
y = run(flatbuffer, x)
print("TFLM: ", y)

expected = np.maximum(x @ weights_data.T + bias_data, 0)
print("numpy:", expected)
assert np.allclose(y, expected)
```


The second output is 0 because the ReLU clipped a negative value.


## Read a Model

`model_editor.read()` parses a flatbuffer into the same tree of objects. The
flatbuffer can come from `build()`, as here, or from a .tflite file made by
any converter.

After reading or building, each tensor and operator has an `index`, its
position in the subgraph's list.

```python
model = model_editor.read(flatbuffer)
subgraph = model.subgraphs[0]

for tensor in subgraph.tensors:
    has_data = tensor.buffer is not None
    print(f"tensor {tensor.index}: {tensor.name} {tensor.shape}, data: {has_data}")

for op in subgraph.operators:
    inputs = [t.name for t in op.inputs]
    outputs = [t.name for t in op.outputs]
    print(f"operator {op.index}: {op.opcode_name} {inputs} -> {outputs}")
```


## Edit a Tensor's Data

Look up a tensor by name with `Subgraph.tensor_by_name()`. A tensor's `array`
property gives its data as a numpy array of the tensor's shape and type.
Assign a new array to `array` to change the data.

Double the weights and the bias. Because the ReLU keeps positive values and
zeroes negative ones, doubling both also doubles the output.

```python
for name in ["weights", "bias"]:
    tensor = subgraph.tensor_by_name(name)
    tensor.array = tensor.array * 2

doubled = run(model.build(), x)
print(doubled)
assert np.allclose(doubled, 2 * y)
```


## Edit an Operator

An operator's `options` property returns its options object. Changes to the
object change the operator.

Remove the ReLU. The second output is now the negative value the ReLU clipped
before.

```python
fully_connected = subgraph.operators[0]
fully_connected.options.fusedActivationFunction = (
    schema.ActivationFunctionType.NONE
)

linear = run(model.build(), x)
print(linear)
assert linear[0, 1] < 0
```


## Add an Operator

To add an operator, create its output tensor, create the operator, and append
it to the subgraph's operators. The interpreter runs operators in list order,
so an operator must come after the operators that produce its inputs.

Add a `LOGISTIC` operator, which applies the sigmoid function, to the end of
the model. It reads the fully connected layer's output, so make its own output
the subgraph's new output.

```python
fc_output = subgraph.tensor_by_name("output")
sigmoid_output = model_editor.Tensor(
    shape=fc_output.shape, dtype=fc_output.dtype, name="sigmoid_output"
)
subgraph.operators.append(
    model_editor.Operator(
        opcode=schema.BuiltinOperator.LOGISTIC,
        inputs=[fc_output],
        outputs=[sigmoid_output],
    )
)
subgraph.outputs = [sigmoid_output]

flatbuffer = model.build()
y = run(flatbuffer, x)
print(y)
assert np.allclose(y, 1 / (1 + np.exp(-linear)), atol=1e-6)
```


Read the built model back to see the new operator and the new tensor.

```python
for op in model_editor.read(flatbuffer).subgraphs[0].operators:
    inputs = [t.name for t in op.inputs]
    outputs = [t.name for t in op.outputs]
    print(f"operator {op.index}: {op.opcode_name} {inputs} -> {outputs}")
```


## Save the Model

Write the model to a .tflite file. Any tool that reads .tflite files
can now open it, and TFLM can run it on a device.

```python
with open("model_editor_tutorial.tflite", "wb") as f:
    f.write(flatbuffer)
print(f"Wrote model_editor_tutorial.tflite, {os.path.getsize('model_editor_tutorial.tflite')} bytes")
```


## Next Steps

The editor covers more than this tutorial shows, such as quantization
parameters, tensors that share a buffer, custom operators, and models with
more than one subgraph. The docstrings of the editor's classes and functions
describe them; for example, run `help(model_editor.Tensor)`.
