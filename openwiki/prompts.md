---
type: "Concept"
title: "Prompts and Prompt Templates"
description: "Prompt templates provide a flexible system for constructing dynamic prompts with variable substitution, message composition, and optional structured output. Templates support multiple formatting engines and compose with Runnables for chain building."
tags: [prompt, template, message-prompt, few-shot, example-selector, partial-application, runnable-interface, structured-output]
verified:
  - by: openwiki/0.5.0
    at: 2026-09-25T14:07:13.637Z
sources:
  - id: openwiki-source-1f4e0a5b877db4f050f2a34c
    resource: repo://libs/core/langchain_core/example_selectors/base.py
  - id: openwiki-source-d533a177a8d9a5dd46f561d9
    resource: repo://libs/core/langchain_core/example_selectors/length_based.py
  - id: openwiki-source-5e027af8cc764d2750129cf1
    resource: repo://libs/core/langchain_core/example_selectors/semantic_similarity.py
  - id: openwiki-source-269af2bb49a21bd6c548b3f0
    resource: repo://libs/core/langchain_core/prompt_values.py
  - id: openwiki-source-03d7415879ed05a392edd62d
    resource: repo://libs/core/langchain_core/prompts/base.py
  - id: openwiki-source-15fdd645c1ee76ae559799c1
    resource: repo://libs/core/langchain_core/prompts/chat.py
  - id: openwiki-source-bc32774051e0e8a931a6fecd
    resource: repo://libs/core/langchain_core/prompts/few_shot.py
  - id: openwiki-source-5549894302ea4dfd5b8f4278
    resource: repo://libs/core/langchain_core/prompts/prompt.py
  - id: openwiki-source-cf81d0ba0a387a7cd9b5dfb8
    resource: repo://libs/core/langchain_core/prompts/string.py
  - id: openwiki-source-204b5e61a019044332bd2dd4
    resource: repo://libs/core/langchain_core/prompts/structured.py
generated: { by: "openwiki/0.5.0", at: "2026-09-25T14:07:13.637Z" }
---

## Overview

LangChain's **prompt templating system** provides a flexible, composable way to construct messages for language models. Prompts accept input variables, format them into message sequences, and optionally parse structured output. The system distinguishes between **string templates** (for raw text) and **chat templates** (sequences of typed messages). **Few-shot prompt templates** add the capability to select and inject examples dynamically, teaching models by demonstration. All prompts implement the `Runnable` interface, enabling composition into chains with models, output parsers, and other components.

## Fundamental Concepts

### Prompt Value Types

Prompts produce `PromptValue` objects that represent formatted input for language models. `PromptValue` is an abstract base class with two main subtypes:

**`StringPromptValue`**: Holds a single string, convertible to both text and messages (wraps the text in a `HumanMessage`).

**`ChatPromptValue`**: Holds a list of `BaseMessage` objects (system, human, AI, tool messages) representing a conversation.

Both types implement `to_string()` and `to_messages()` methods, allowing seamless conversion between chat and text-only APIs.

```python
from langchain_core.prompt_values import StringPromptValue, ChatPromptValue
from langchain_core.messages import SystemMessage, HumanMessage

# String prompt value
string_prompt = StringPromptValue(text="Hello, world!")
string_prompt.to_string()      # "Hello, world!"
string_prompt.to_messages()    # [HumanMessage(content="Hello, world!")]

# Chat prompt value
messages = [
    SystemMessage(content="You are helpful."),
    HumanMessage(content="What is 2+2?"),
]
chat_prompt = ChatPromptValue(messages=messages)
chat_prompt.to_string()        # concatenated message text
chat_prompt.to_messages()      # [SystemMessage(...), HumanMessage(...)]
```

### Prompt Types

LangChain provides two main categories of prompts:

#### PromptTemplate (StringPromptTemplate)

A `PromptTemplate` wraps a single string template with variable placeholders. The template is formatted using one of three engines:

- **f-string** (default): Python f-string syntax. Fast, supports arbitrary expressions in `{...}` brackets with proper escaping via `{{` and `}}`.
- **mustache**: Mustache syntax using `{{variable}}`. Safer for user-controlled templates.
- **jinja2**: Full Jinja2 templating. Supports conditionals, loops, and filters, but poses security risks if templates come from untrusted sources; LangChain uses `SandboxedEnvironment` by default for defense-in-depth.

**Key properties:**
- `template`: The template string.
- `input_variables`: List of variable names that must be provided during formatting.
- `partial_variables`: Pre-filled variables; reduce required inputs when formatting.
- `template_format`: Which engine to use (`f-string`, `mustache`, or `jinja2`).

```python
from langchain_core.prompts import PromptTemplate

# Simple f-string prompt
prompt = PromptTemplate.from_template("Tell me about {topic}")
output = prompt.format(topic="machine learning")

# Jinja2 with conditionals
prompt = PromptTemplate(
    template="{% if detailed %}Detailed:{% endif %} {content}",
    template_format="jinja2",
    input_variables=["content"],
    partial_variables={"detailed": True}
)

# Partial variables reduce required inputs
prompt = PromptTemplate(
    template="User: {name}, Topic: {topic}",
    input_variables=["topic"],
    partial_variables={"name": "Alice"}
)
result = prompt.format(topic="AI")  # name is already set
```

#### ChatPromptTemplate

A `ChatPromptTemplate` sequences message prompt templates into a conversation structure. Each message has a role (system, human, ai, tool, etc.) and content. This aligns with the message-based API of chat models like GPT-4 and Claude.

**Constructor patterns:**

```python
from langchain_core.prompts import ChatPromptTemplate

# Tuple shorthand (recommended)
template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("human", "Hello, {name}"),
    ("ai", "Hi {name}! How can I help?"),
    ("human", "{user_input}"),
])

# Direct constructor
template = ChatPromptTemplate([
    ("system", "You are a helpful assistant."),
    ("human", "Hello, {name}"),
])

# from_template shorthand (single human message)
template = ChatPromptTemplate.from_template("Answer this: {question}")
# Equivalent to: ChatPromptTemplate.from_messages([("human", "Answer this: {question}")])
```

**Supported message types in the shorthand syntax:**
- `"system"` → `SystemMessagePromptTemplate`
- `"human"` / `"user"` → `HumanMessagePromptTemplate`
- `"ai"` / `"assistant"` → `AIMessagePromptTemplate`
- `"tool"` / `"function"` → `ToolMessagePromptTemplate` / `FunctionMessagePromptTemplate`
- `"placeholder"` → `MessagesPlaceholder` for dynamic message lists

**Key methods:**
- `format_messages(**kwargs)`: Returns a list of `BaseMessage` objects.
- `invoke(dict)` or `invoke(single_value)`: Runnable interface, returns `ChatPromptValue` containing formatted messages.
- `format(**kwargs)`: Converts message list to a single string (useful for debugging or non-chat APIs).

#### MessagesPlaceholder

A `MessagesPlaceholder` injects a pre-formatted list of messages at a specific point in the prompt. This is essential for maintaining conversation history.

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder("chat_history", optional=True),  # optional=True allows empty list
    ("human", "{question}"),
])

# Pass conversation history
result = template.invoke({
    "chat_history": [
        ("human", "What's 2+2?"),
        ("ai", "4"),
    ],
    "question": "And 3+3?",
})
# Messages: [system, human, ai, human]
```

The `optional=True` flag allows the placeholder to be omitted from inputs; if not provided, an empty list is substituted. The `n_messages` parameter limits how many recent messages are included (useful for token budgets).

```python
# Limit to last 5 messages only
placeholder = MessagesPlaceholder("history", n_messages=5)
```

### Template Variable Substitution

Prompts automatically detect variable names from template syntax and require them at format time.

```python
from langchain_core.prompts import PromptTemplate

prompt = PromptTemplate.from_template("Q: {question}\nA: {answer}")
print(prompt.input_variables)  # ['answer', 'question']

# Variables are validated at runtime
try:
    prompt.format(question="What?")  # Missing 'answer'
except KeyError as e:
    print(f"Error: {e}")
```

**Partial application** pre-fills some variables, reducing the required input set:

```python
prompt = PromptTemplate.from_template("User: {name}, Question: {question}")
partial_prompt = prompt.partial(name="Bob")  # Bind 'name'
output = partial_prompt.format(question="How are you?")
# Only 'question' is required now
```

The `partial()` method returns a **new** `PromptTemplate` instance with updated `input_variables` and `partial_variables`; the original is unchanged, enabling safe composition and caching.

**Single-variable auto-wrapping**: When a prompt has exactly **one** input variable, the template can accept a non-dict argument directly:

```python
template = ChatPromptTemplate.from_messages([
    ("system", "You are a bot."),
    ("human", "{input}"),
])
result = template.invoke("Hello!")  # Auto-wraps as {"input": "Hello!"}
```

## Few-Shot Prompt Templates

Few-shot learning teaches models by providing input-output examples before the user's actual query. LangChain provides two patterns: one for string prompts and one for chat-based prompts.

### FewShotPromptTemplate

`FewShotPromptTemplate` formats examples into a single string prompt.

**Structure:**
```
[prefix]

[formatted example 1]

[formatted example 2]

...

[suffix]
```

**Components:**
- `prefix`: Text before examples (optional).
- `example_prompt`: A `PromptTemplate` specifying how each example is formatted.
- `examples` or `example_selector`: Source of examples (either a fixed list or dynamic selector).
- `suffix`: Text after examples. Usually contains the actual task and placeholders for the new input.
- `example_separator`: String joining prefix, examples, and suffix (default: `"\n\n"`).

```python
from langchain_core.prompts import PromptTemplate, FewShotPromptTemplate

examples = [
    {"input": "happy", "output": "sad"},
    {"input": "tall", "output": "short"},
]

example_prompt = PromptTemplate(
    template="Input: {input}\nOutput: {output}",
    input_variables=["input", "output"],
)

prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
    suffix="Input: {input}\nOutput:",
    input_variables=["input"],
)

output = prompt.format(input="big")
# Output:
# Input: happy
# Output: sad
#
# Input: tall
# Output: short
#
# Input: big
# Output:
```

### FewShotChatMessagePromptTemplate

`FewShotChatMessagePromptTemplate` embeds examples as message pairs within a chat sequence.

```python
from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
)

examples = [
    {"input": "2+2", "output": "4"},
    {"input": "2+3", "output": "5"},
]

example_prompt = ChatPromptTemplate.from_messages([
    ("human", "What is {input}?"),
    ("ai", "{output}"),
])

few_shot = FewShotChatMessagePromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
)

template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful math tutor."),
    few_shot,
    ("human", "What is {input}?"),
])

result = template.invoke({"input": "4+4"})
# Messages: [system, human(2+2?), ai(4), human(2+3?), ai(5), human(4+4?)]
```

## Example Selectors

Instead of using a fixed list of examples, an **example selector** dynamically picks relevant examples based on the input. This optimizes prompt length and relevance.

### BaseExampleSelector Interface

All selectors implement:

```python
class BaseExampleSelector:
    def add_example(self, example: dict[str, str]) -> Any:
        """Add a new example to the store."""
        
    async def aadd_example(self, example: dict[str, str]) -> Any:
        """Async add a new example to the store."""
        
    def select_examples(self, input_variables: dict[str, str]) -> list[dict[str, Any]]:
        """Select which examples to use based on inputs."""
        
    async def aselect_examples(self, input_variables: dict[str, str]) -> list[dict[str, Any]]:
        """Async select which examples to use based on inputs."""
```

### SemanticSimilarityExampleSelector

Embeds examples and input into a vector space, retrieving the `k` most similar examples. Requires a `VectorStore` and embeddings model.

```python
from langchain_core.example_selectors import SemanticSimilarityExampleSelector
from langchain_core.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate, FewShotPromptTemplate

examples = [
    {"input": "happy", "output": "sad"},
    {"input": "tall", "output": "short"},
    {"input": "energetic", "output": "lethargic"},
    {"input": "sunny", "output": "gloomy"},
]

# Create vector store from example texts
to_vectorize = [" ".join(example.values()) for example in examples]
embeddings = OpenAIEmbeddings()
vectorstore = Chroma.from_texts(to_vectorize, embeddings, metadatas=examples)

selector = SemanticSimilarityExampleSelector(
    vectorstore=vectorstore,
    k=2,  # Always return 2 examples
)

example_prompt = PromptTemplate(
    template="Input: {input}\nOutput: {output}",
    input_variables=["input", "output"],
)

prompt = FewShotPromptTemplate(
    example_selector=selector,
    example_prompt=example_prompt,
    suffix="Input: {input}\nOutput:",
    input_variables=["input"],
)

# When formatting, the selector retrieves the 2 most similar examples to "bright"
output = prompt.format(input="bright")
```

**Key parameters:**
- `vectorstore`: VectorStore containing embedded examples.
- `k`: Number of examples to return (default: 4).
- `input_keys`: Optional filter to use only specific keys for similarity search (e.g., only the "input" field, not "output").
- `example_keys`: Optional filter to include only certain keys in returned examples.
- `vectorstore_kwargs`: Extra arguments passed to the vectorstore's `similarity_search` method.

### LengthBasedExampleSelector

Selects examples greedily up to a maximum token/word count, preventing prompt length overflow. Useful when token budgets are tight.

```python
from langchain_core.example_selectors import LengthBasedExampleSelector
from langchain_core.prompts import PromptTemplate, FewShotPromptTemplate

examples = [
    {"input": "happy", "output": "sad"},
    {"input": "tall", "output": "short"},
    {"input": "energetic", "output": "lethargic"},
]

example_prompt = PromptTemplate(
    template="Input: {input}\nOutput: {output}",
    input_variables=["input", "output"],
)

selector = LengthBasedExampleSelector(
    examples=examples,
    example_prompt=example_prompt,
    max_length=50,  # Limit prompt to ~50 words
    get_text_length=lambda x: len(x.split()),  # Custom length function
)

prompt = FewShotPromptTemplate(
    example_selector=selector,
    example_prompt=example_prompt,
    suffix="Input: {input}\nOutput:",
    input_variables=["input"],
)

# Selector returns only as many examples as fit within max_length
output = prompt.format(input="fast")
```

**Key parameters:**
- `examples`: List of all available examples.
- `max_length`: Maximum prompt length (tokens or words, determined by `get_text_length`).
- `get_text_length`: Function to measure prompt length; defaults to word count via regex.

**Behavior:** Examples are iterated in order; the selector stops adding when the next example would exceed `max_length`. This is greedy, not optimal, but fast and predictable.

## Structured Output Prompts

The `StructuredPrompt` (beta) combines a `ChatPromptTemplate` with a Pydantic schema, enabling the model to produce JSON output matching a specific schema.

```python
from pydantic import BaseModel
from langchain_core.prompts import StructuredPrompt

class QuestionAnswer(BaseModel):
    question: str
    answer: str

template = StructuredPrompt.from_messages_and_schema(
    messages=[
        ("system", "You are a helpful assistant."),
        ("human", "{input}"),
    ],
    schema=QuestionAnswer,
)

# When invoked with a model supporting structured output,
# the model is instructed to return JSON matching QuestionAnswer
result = template.invoke({"input": "What is LangChain?"})
```

This is useful for tasks requiring consistent, parseable output (e.g., fact extraction, data classification).

## Runnable Interface and Chaining

All prompts inherit from `RunnableSerializable`, making them compatible with LangChain's chain-building system.

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

template = ChatPromptTemplate.from_messages([
    ("system", "You are a poet."),
    ("human", "Write a poem about {topic}"),
])

model = ChatOpenAI(model="gpt-4o")
parser = StrOutputParser()

# Chain: prompt → model → parser
chain = template | model | parser

result = chain.invoke({"topic": "the internet"})
print(result)
```

**Key methods:**
- `invoke(dict) -> PromptValue`: Synchronous formatting.
- `ainvoke(dict) -> PromptValue`: Asynchronous formatting.
- `stream(dict)`: Streaming mode (rarely used for prompts, more common downstream).
- `batch(list[dict])`: Batch formatting multiple inputs.

The `invoke()` method also integrates with LangChain's tracing system: metadata and tags are automatically recorded and propagated to LangSmith and other observability backends.

## Prompt Composition

Prompts compose via the `+` operator, merging messages and variables.

```python
from langchain_core.prompts import ChatPromptTemplate

system = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Your name is {bot_name}."),
])

conversation = ChatPromptTemplate.from_messages([
    ("human", "{user_input}"),
])

combined = system + conversation
# Equivalent to:
# ChatPromptTemplate([
#     ("system", "You are a helpful assistant. Your name is {bot_name}."),
#     ("human", "{user_input}"),
# ])

result = combined.invoke({"bot_name": "Alice", "user_input": "Hello!"})
```

**Rules:**
- When combining `ChatPromptTemplate` instances, messages are concatenated.
- Input variables from both templates are merged.
- Partial variables are merged; conflicting keys raise an error.
- You can also compose with `BaseMessagePromptTemplate`, `BaseMessage`, or raw strings (strings are wrapped in `HumanMessagePromptTemplate`).

## Prompt Serialization and Loading

**Note:** Prompt serialization and loading via the old `save()` / `load_prompt_from_config()` API is deprecated in favor of using `dumpd()` / `loads()` from `langchain_core.load`.

To load a prompt from a JSON or YAML file, use the modern LangChain serialization API:

```python
from langchain_core.load import loads
import json

with open("prompt.json") as f:
    prompt_dict = json.load(f)

prompt = loads(prompt_dict)
# Returns a deserialized PromptTemplate or ChatPromptTemplate
```

Prompts can be serialized to JSON using `dumpd()` from `langchain_core.load`, enabling version control and sharing:

```python
from langchain_core.load import dumpd
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are helpful."),
    ("human", "{input}"),
])

prompt_dict = dumpd(prompt)
# Contains nested structure compatible with loads()
```

The serialized format includes all template metadata (variable names, partial variables, template format) but excludes `FewShotPromptTemplate` and dynamic selectors, which are not serializable.

## Security Considerations

### Template Injection

When constructing prompts from user input, use **partial variables** or **input variables** instead of string concatenation:

```python
# UNSAFE: Vulnerable to prompt injection
user_input = input("Enter text: ")
template = f"User said: {user_input}"  # Don't do this

# SAFE: Use variable substitution
from langchain_core.prompts import PromptTemplate
prompt = PromptTemplate.from_template("User said: {user_input}")
output = prompt.format(user_input=user_input)
```

### Jinja2 Sandboxing

When using Jinja2 templates, LangChain applies `SandboxedEnvironment` by default, blocking access to dunder attributes (`__class__`, `__globals__`, etc.). However:

- **Do not accept Jinja2 templates from untrusted sources.** Sandboxing is best-effort, not foolproof.
- Regular method calls and attribute access are still allowed (e.g., `obj.method()`).
- If you must use Jinja2, prefer `f-string` or `mustache` for untrusted inputs.

```python
# Safe: f-string template from user, validated at construction time
from langchain_core.prompts import PromptTemplate
prompt = PromptTemplate(
    template="Hello {name}",  # User-provided, but simple variable syntax
    input_variables=["name"],
)
```

## Lifecycle and State

Prompt templates are **immutable** in the functional sense: calling `format()` or `invoke()` does not mutate the template. Methods like `partial()` return new instances.

```python
original = PromptTemplate.from_template("Say {text}")
partial = original.partial(text="hello")  # Returns a NEW PromptTemplate

# original is unchanged
print(original.input_variables)  # ['text']
print(partial.input_variables)   # []
```

This immutability enables safe composition and caching in pipelines.

## Observability and Tracing

All prompts support LangChain's standard tracing and observability hooks:

```python
template = ChatPromptTemplate.from_messages([
    ("system", "You are helpful."),
    ("human", "{input}"),
])

# Add metadata for tracing
template_with_metadata = template.with_config({
    "metadata": {"version": "1.0"},
    "tags": ["important"],
})

result = template_with_metadata.invoke({"input": "hello"})
# The invoke is traced with the given metadata
```

Metadata and tags are propagated to LangSmith and other observability backends, enabling debugging and performance analysis.
