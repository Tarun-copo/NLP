Natural Language Processing (NLP): A Beginner-Friendly Guide
A practical introduction to NLP, NLU, NLG, vectors, embeddings, text encoding, Named Entity Recognition (NER), and Part-of-Speech (POS) tagging. This README uses simple examples to explain how machines process language and why the choice of numerical representation matters.
Table of Contents
What is NLP?
NLU vs NLG
What is a vector?
What are embeddings?
Embeddings vs vectors
One-hot encoding vs label encoding: limitations
NER vs POS tagging
Putting it all together
Further reading
---
1. What is NLP?
Natural Language Processing (NLP) is a field of AI that helps computers work with human language in text and speech form. NLP draws on computer science, linguistics, and machine learning.
Common NLP applications:
Sentiment analysis: Is a review positive or negative?
Search and question answering: Which documents answer a question?
Machine translation: Translate between languages.
Text summarization: Produce a shorter version of a document.
Information extraction: Find people, organizations, dates, or locations.
Chatbots and assistants: Interpret messages and produce responses.
Example: Given `"Book a flight to Hyderabad tomorrow"`, an NLP system might extract an intent (`book_flight`), destination (`Hyderabad`), and relative date (`tomorrow`). Resolving the date requires context such as the current date and timezone.
2. NLU vs NLG
Both are closely related areas within NLP.
NLU: Natural Language Understanding
Goal: Interpret the meaning, intent, and context of input language.
Example:
Input: `"Can you tell me the weather in Delhi?"`
Possible NLU result: `intent = weather_query`, `location = Delhi`
Typical tasks include intent classification, entity extraction, semantic interpretation, and question understanding.
NLG: Natural Language Generation
Goal: Produce understandable language from data, instructions, or an internal representation.
Example:
Input data: `city = Delhi`, `temperature = 28°C`, `condition = sunny`
Possible NLG result: `"It's sunny and 28°C in Delhi."`
Typical tasks include response generation, report writing, and text summarization.
Quick comparison
Aspect	NLU	NLG
Main direction	Language → interpreted meaning	Data/context → language
Key question	"What does the user mean?"	"How should the system say it?"
Example	Detect `cancel_order` intent	Generate `"Your order has been cancelled."`
> **Remember:** NLU focuses on interpreting the input; NLG focuses on producing the output. In modern models, these functions may be integrated rather than implemented as separate modules.
3. What is a vector?
A vector is an ordered list of numbers. In machine learning, vectors can represent text, images, feature values, and many other things.
```text
v = [0.2, -0.7, 0.5]
```
This vector has 3 dimensions because it has three components. A vector is a mathematical data structure, not necessarily a meaning-aware representation.
Text-related examples of vectors:
A one-hot vector: `[0, 1, 0, 0]`
A bag-of-words count vector: `[2, 0, 1, 3]`
An embedding vector (illustrative): `[0.12, -0.41, 0.83]`
Vectors can be compared using metrics such as cosine similarity, but whether that comparison reflects linguistic meaning depends on how the vectors were produced.
4. What are embeddings?
Embeddings are learned or otherwise constructed numerical representations that place items such as words, sentences, or documents into a vector space. They are designed so that useful relationships can be represented by their positions in that space.
Example (illustrative values, not model-generated):
```text
"cat"  → [0.80, 0.20, 0.10]
"dog"  → [0.76, 0.25, 0.14]
"car"  → [0.10, 0.85, 0.70]
```
Here, `cat` and `dog` have similar numbers, suggesting similarity in this hypothetical embedding space. Actual embeddings depend on the model, training data, and task.
Why embeddings are useful
Dense representations: Typically many nonzero values, unlike one-hot vectors.
Compact representations: Often fewer dimensions than a large vocabulary-sized one-hot vector.
Useful relationships: Trained embeddings can reflect semantic or contextual patterns.
Downstream applications: Semantic search, clustering, recommendations, classification, and retrieval-augmented generation (RAG).
Static vs contextual embeddings
Static word embedding: A word usually has one fixed vector regardless of sentence context.
Contextual embedding: The representation can change based on surrounding text.
For example, `"bank"` in `"river bank"` versus `"bank account"` has different meanings. A contextual model can give those occurrences different representations.
> **Important:** Embeddings **do not guarantee** perfect semantic understanding. Their usefulness and similarity structure depend on the training objective, language, domain, and model.
5. Embeddings vs vectors
Core distinction: An embedding is a type of vector representation; not every vector is an embedding.
Feature	Vector	Embedding
Meaning	Any ordered list of numbers	A representation of an item in a learned/structured vector space
Must be learned?	No	Often learned; can also be constructed through dimensionality reduction
Encodes semantic similarity?	Not necessarily	Often designed to capture useful relationships
Dimensionality	Can be any size	Frequently compact relative to sparse one-hot encodings
Example	`[1, 0, 0]`	`[0.32, -0.14, 0.71]` (illustrative)
Analogy: A vector is the numerical format; an embedding is a meaningful representation expressed in that format.
6. One-hot encoding vs label encoding: limitations
Machine-learning algorithms generally need numerical representations. Two basic encoding approaches are label/integer encoding and one-hot encoding, but neither directly captures linguistic meaning.
A. Label encoding (integer IDs)
Give each token a different integer:
```text
cat → 0
dog → 1
car → 2
```
Problem: If integers are treated as continuous numeric features, a model can mistakenly interpret arbitrary order or distance (`car = 2` vs `cat = 0`) as meaningful. The numbers reflect assigned IDs, not semantic closeness.
Important nuance: Integer token IDs are normal and useful as lookup keys for an embedding layer. The problem is feeding raw IDs to a model as though their numeric magnitudes represent meaning.
B. One-hot encoding
For a vocabulary of three tokens:
```text
cat → [1, 0, 0]
dog → [0, 1, 0]
car → [0, 0, 1]
```
Limitations for representing language meaning:
High dimensionality: With 50,000 vocabulary entries, each word's one-hot vector has 50,000 positions.
Sparse representations: Almost every value is zero.
No built-in similarity: Distinct one-hot word vectors are orthogonal, so `cat` is no closer to `dog` than to `car` based on these vectors alone.
Vocabulary dependence: New/out-of-vocabulary words require additional handling.
Is one-hot encoding always a bad choice?
No. It can work well for small categorical features or as an intermediate mechanism for selecting embedding rows. Likewise, label encoding is appropriate for class targets and token-index lookups. What is generally unsuitable is treating these basic encodings by themselves as rich semantic representations for large-vocabulary NLP tasks.
What is usually preferred for semantic text tasks?
Use trained word, token, sentence, or document embeddings, depending on your task. These representations can capture relationships and are often more compact. Traditional bag-of-words or TF-IDF features can still be strong baselines for some classification and information-retrieval tasks.
Representation	Advantage	Main limitation for semantics
Label/integer ID	Simple, compact identifier	Arbitrary magnitude/order
One-hot vector	Unambiguous category representation	Large, sparse; no intrinsic similarity
TF-IDF vector	Useful word importance baseline	Mostly lexical overlap, limited context
Embedding	Can capture learned semantic/contextual patterns	Depends on model and training; may introduce errors or bias
7. NER vs POS tagging
Two NLP tasks often mentioned together solve different problems.
NER: Named Entity Recognition
Purpose: Detect and classify mentions of named entities or other predefined entity categories, often over multiple tokens.
Common labels include:
`PERSON`: person name
`ORG`: organization
`GPE`: geopolitical place (city, country, etc.)
`DATE`: date expression
Example:
```text
Sentence: "Riya joined Microsoft in Hyderabad on Monday."

Example NER annotations:
Riya      → PERSON
Microsoft → ORG
Hyderabad → GPE
Monday    → DATE
```
Note: Label sets depend on the tool and model. Some systems treat date expressions as named entities even though they are not proper names.
POS: Part-of-Speech tagging
Purpose: Label tokens by grammatical role in a sentence.
Common tags include:
`PROPN`: proper noun
`NOUN`: common noun
`VERB`: verb
`ADP`: adposition/preposition
`ADJ`: adjective
Using the same sentence, illustrative coarse-grained POS tags:
```text
Riya      → PROPN
joined    → VERB
Microsoft → PROPN
in        → ADP
Hyderabad → PROPN
on        → ADP
Monday    → PROPN
.         → PUNCT
```
NER vs POS: at a glance
Question	NER	POS
What does it identify?	Entity mentions and their types	Grammatical roles of tokens
Typical output unit	One token or a span of several tokens	Typically each token
Example for `Microsoft`	`ORG`	`PROPN`
Example for `joined`	Usually not a named entity	`VERB`
Common use	Information extraction, document indexing	Parsing, grammatical analysis, lemmatization
