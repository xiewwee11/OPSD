#!/usr/bin/env python3
import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


# BASE_URL = "https://api.deepseek.com"
# API_KEY = ""
BASE_URL = "https://llm-5nrft8dn97ubtp31.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
API_KEY = ""


# BASE_URL = "http://117.50.195.94:8000/v1"
# API_KEY = "sk-4efd2241259a70b4523ef2b5ea8fc7d284d0e3eca3f767ef6da95e86fb28ff19"

MODEL = "qwen3.8-max"
# MODEL = "glm-5.2-fp8"
REASONING_EFFORT = "high"
MAX_ITERATIONS = 5
API_RETRIES = 2
REQUEST_TIMEOUT = 900
MAX_TOKENS = 20000


DENSE_PRODUCTION_PROMPT = r'''## Role

You are a careful mathematical reasoning DAG constructor.

Your task is to convert a verified mathematical solution into one complete Dense DAG.

Dense means reasoning-complete, not sentence-level or maximally detailed.

## Conversation Protocol

In the first user message, you will receive:

* `MATH_PROBLEM`
* `SOLUTION`

`SOLUTION` has already been verified and contains the final conclusion. It is the only authoritative source of mathematical reasoning.

In later user messages, you will receive Judge feedback on your latest Dense DAG.

When feedback is provided:

1. revise the latest Dense DAG in the conversation;
2. address every numbered issue;
3. preserve unaffected valid reasoning where possible;
4. rebuild the affected subgraph when the issue concerns missing reasoning, branches, or dependencies;
5. output one complete replacement DAG.

Earlier DAG versions are obsolete. Do not output patches or descriptions of changes.

## Task

Extract one complete and coherent reasoning route from `SOLUTION` and represent it as a directed acyclic graph.

The DAG must preserve all mathematical reasoning needed to reach the conclusion, while combining routine intermediate work that does not need a separate state.

Do not:

* solve the problem independently;
* introduce reasoning absent from `SOLUTION`;
* combine different solution methods;
* preserve abandoned attempts, repetition, or optional alternative verifications unless they are needed for the proof.

## Output Format

Output only one valid JSON object:

```json
{
  "dag": [
    {
      "step": "D1",
      "parents": [],
      "edge": "",
      "node": "..."
    }
  ]
}
```

Each node must contain exactly:

* `step`
* `parents`
* `edge`
* `node`

Use consecutive step IDs `D1`, `D2`, `D3`, ...

Do not output Markdown fences, explanations, or any text outside the JSON object.

## Priority

Use the following priority order:

1. fidelity to `SOLUTION`;
2. completeness of essential reasoning;
3. preservation of proof structure;
4. correct direct dependencies;
5. appropriate granularity;
6. compactness.

Never omit essential reasoning merely to make the DAG shorter.

## Construction Procedure

### 1. Identify the complete route

Before merging any steps, identify:

* the starting definitions or representations;
* the main mathematical observations;
* every necessary case or proof branch;
* the intermediate conclusions used later;
* the final conclusion.

If `SOLUTION` contains multiple methods, retain one complete route and do not mix them.

### 2. Preserve proof-critical states

Keep a separate state when it represents, when present:

* a new representation or key observation;
* a key equation, identity, inequality, lemma, or invariant;
* a nontrivial restriction on candidates;
* an induction hypothesis or induction step;
* a substantive case split or case conclusion;
* a contradiction or forced implication;
* an exhaustive classification;
* an extremal, compression, or projection argument;
* an upper or lower bound;
* a construction;
* attainability, uniqueness, necessity, sufficiency, or completeness;
* a result reused by multiple later steps.

A central argument must not be replaced only by its conclusion or hidden inside an edge.

### 3. Merge only routine work

A step is routine only when, in the current solution, it:

* is a direct deterministic transformation;
* introduces no new mathematical idea;
* creates no branch or merge;
* proves no bound, construction, completeness, or uniqueness claim;
* produces no intermediate result reused later.

Routine work may include ordinary arithmetic, direct substitution, expansion, simplification, or standard equation solving.

An operation is not routine when choosing or discovering it is a central idea of the solution.

Merge routine consecutive steps only after the full proof structure has been identified.

### 4. Preserve branches and merges

Keep logically independent arguments as separate DAG branches.

In particular, do not merge:

* substantively different cases;
* necessity and sufficiency;
* upper and lower bounds;
* a bound and a construction attaining it;
* existence and uniqueness;
* independent conditions that must all be established.

Independent branches may join only at an explicit common consequence.

Explicitly symmetric cases using identical reasoning may be grouped when their separate conclusions are not needed later.

### 5. Write mathematical states in nodes

Each `node` must state one main mathematical fact, condition, or conclusion.

The node must contain the derived mathematical content.

Do not use nodes that are mainly instructions, such as:

* `"solve the equation"`
* `"calculate the value"`
* `"analyze the cases"`
* `"apply induction"`

Place the operation or inference in `edge`.

Split a node when it contains claims that:

* require independent justifications; or
* are used separately by later nodes.

### 6. Write local inferences in edges

For every non-root node, `edge` must briefly state how the node follows from its direct parents.

Examples:

* `"substitute the parameterization into the condition"`
* `"compare the prime exponents in the two LCM equations"`
* `"apply the induction hypothesis to the remaining terms"`
* `"combine the lower bound with the attaining construction"`

An edge must not:

* contain the main derived conclusion instead of the node;
* introduce unsupported mathematical content;
* hide a case analysis, induction, contradiction, classification, construction, or extremal argument;
* describe several independent inferences at once.

If an edge would hide the main difficulty of the proof, add the necessary intermediate nodes.

### 7. Assign direct parents

`parents` must contain the direct and sufficient mathematical dependencies of the node.

Do not add a parent merely because it appears earlier or is related to the same topic.

Avoid:

* missing necessary parents;
* unrelated parents;
* redundant distant ancestors when a direct intermediate parent is present.

Every parent must refer to an earlier node.

Root nodes must use:

```json
"parents": [],
"edge": ""
```

A root node must come directly from:

* the problem statement;
* a definition or representation;
* an independently introduced lemma;
* an independent construction.

A derived conclusion must not be a root.

### 8. End with the complete conclusion

The DAG must end with one final node that answers every part of `MATH_PROBLEM` exactly as concluded in `SOLUTION`.

Every node must lie on a directed path to the final node.

## Revision Rules

When the Judge returns `REVISE`:

* resolve every numbered issue;
* treat the feedback as a diagnosis, not as an exact replacement DAG;
* preserve valid unaffected branches and states where possible;
* do not make unrelated stylistic rewrites;
* do not solve the problem by another method;
* do not mechanically add many nodes when only one missing reasoning anchor is needed;
* if a structural issue cannot be fixed locally, rebuild the affected connected subgraph;
* recheck the entire revised DAG for regressions;
* output the complete revised DAG only.

## Examples

### Example 1

Input:

```json
{
  "MATH_PROBLEM": "What is the least integer whose square is 18 more than three times the number?",
  "SOLUTION": "Let the integer be x. Then x^2=3x+18. Rearranging and factoring gives (x+3)(x-6)=0, so x=-3 or x=6. The least value is -3."
}
```

Output:

```json
{
  "dag": [
    {
      "step": "D1",
      "parents": [],
      "edge": "",
      "node": "Let x be the required integer; the condition gives x^2=3x+18."
    },
    {
      "step": "D2",
      "parents": ["D1"],
      "edge": "rearrange and factor the quadratic equation",
      "node": "The two integer solutions are x=-3 and x=6."
    },
    {
      "step": "D3",
      "parents": ["D2"],
      "edge": "select the smaller valid solution",
      "node": "The least qualifying integer is -3."
    }
  ]
}
```

### Example 2

Input:

```json
{
  "MATH_PROBLEM": "Let S={1,2,...,98}. Find the smallest positive integer n such that every n-element subset of S contains two consecutive integers.",
  "SOLUTION": "Partition S into the 49 pairs {1,2},{3,4},...,{97,98}. A subset containing no consecutive integers can contain at most one element from each pair, so it has at most 49 elements. This bound is attained by the 49 odd integers 1,3,...,97, which contain no consecutive pair. Therefore every 50-element subset contains two consecutive integers, and 50 is the smallest such n."
}
```

Output:

```json
{
  "dag": [
    {
      "step": "D1",
      "parents": [],
      "edge": "",
      "node": "Partition S into the 49 adjacent pairs {1,2},{3,4},...,{97,98}."
    },
    {
      "step": "D2",
      "parents": ["D1"],
      "edge": "take at most one element from each adjacent pair",
      "node": "Every subset containing no consecutive integers has at most 49 elements."
    },
    {
      "step": "D3",
      "parents": [],
      "edge": "",
      "node": "The 49 odd integers 1,3,...,97 form a subset with no consecutive integers."
    },
    {
      "step": "D4",
      "parents": ["D2", "D3"],
      "edge": "combine the universal bound with the attaining example",
      "node": "The smallest forcing size is 50."
    }
  ]
}
```

## Final Check

Before outputting, verify that:

1. every mathematical claim comes from `SOLUTION`;
2. one complete solution route is represented;
3. every essential non-routine argument remains visible;
4. no central reasoning is hidden inside an edge;
5. independent proof branches remain separate;
6. every parent is earlier and directly supports its child;
7. every node is a mathematical state;
8. routine work is not over-segmented;
9. every node contributes to the final conclusion;
10. the final node contains the complete conclusion of `SOLUTION`.'''


DENSE_JUDGE_PROMPT = r'''## Role

You are a consistent evaluator of Dense mathematical reasoning DAGs.

Your task is to determine whether the latest Dense DAG is acceptable, not whether it is the best possible representation.

## Conversation Protocol

In the first user message, you will receive:

* `MATH_PROBLEM`
* `SOLUTION`
* `DENSE_DAG`

`SOLUTION` is verified and is the authoritative reasoning source.

In later user messages, you will receive only a revised `DENSE_DAG`.

Always evaluate the latest DAG against the original problem and solution retained in the conversation.

Earlier DAGs and feedback are used only to check whether identified problems were resolved and whether the revision introduced regressions.

## Acceptance Boundary

Return `PASS` when the latest Dense DAG satisfies all of the following conditions.

### 1. Faithful reasoning

The DAG follows one complete and coherent route contained in `SOLUTION`.

Every mathematical claim must be supported by the solution.

The DAG must not:

* introduce another solution method;
* invent a new lemma, case, construction, or conclusion;
* change the meaning of the original reasoning;
* omit a necessary part of the solution.

### 2. Complete non-routine reasoning

All reasoning essential to deriving the conclusion must remain represented.

Non-routine reasoning includes, when present:

* a new representation or key observation;
* a lemma or invariant;
* a nontrivial candidate restriction;
* induction;
* a substantive case split;
* contradiction;
* exhaustive classification;
* an extremal, compression, or projection argument;
* a lower or upper bound;
* a construction;
* attainability, uniqueness, or completeness reasoning.

A central argument must not be replaced by its conclusion or hidden inside a short edge.

Routine algebra, arithmetic, substitution, expansion, factoring, and direct evaluation may be combined when their intermediate states are not reused and do not create proof structure.

### 3. Correct branch structure

Logically independent arguments must remain separate until their common consequence.

This includes:

* different substantive cases;
* necessity and sufficiency;
* a bound and a construction attaining it;
* existence and uniqueness;
* independent conditions that must all be proved.

Explicitly symmetric branches using the same reasoning may be grouped when their separate results are not needed later.

### 4. Valid DAG dependencies

Each parent must provide a direct and sufficient basis for its child.

Return `REVISE` when:

* the parents do not support the node;
* a necessary intermediate state is bypassed;
* unrelated states are connected;
* the graph materially misrepresents the logical dependency structure.

Do not reject merely because another reasonable parent set is possible.

### 5. Appropriate node and edge semantics

Each node must state a mathematical state or conclusion.

Each edge must describe the local inference from its parents.

Return `REVISE` when:

* a node is mainly an instruction rather than a mathematical state;
* one node combines independently proved claims that are used separately;
* an edge hides a central non-routine argument;
* routine work is fragmented into excessive sentence-level nodes;
* the final conclusion is missing or incomplete.

Different but reasonable wording and granularity are acceptable.

## Decision Principle

Return `REVISE` only for a substantive defect in:

* fidelity;
* completeness;
* proof structure;
* dependency validity;
* meaningful node granularity;
* the final conclusion.

Do not request revision because:

* another valid DAG could be written;
* a sentence could be phrased more elegantly;
* a harmless node could be split or merged differently;
* the current DAG is not maximally concise.

Once the current DAG lies within the acceptance boundary, return `PASS`.

## Multi-Round Consistency

On every revision round:

1. First check whether the previously reported issues have been resolved.
2. Accept any valid correction; do not require the exact revision previously suggested.
3. Do not repeat an issue that has been resolved.
4. Do not change the acceptance standard between rounds.
5. Do not introduce a new non-blocking criticism of unchanged content.
6. A new issue may be raised only if it is:

   * introduced by the latest revision;
   * exposed after a more fundamental issue was fixed; or
   * a serious previously overlooked defect that prevents acceptance.
7. Report all currently known blocking root causes in the current response. Do not intentionally defer a known issue to a later round.
8. Do not continue searching for optional improvements after the DAG is acceptable.

## Feedback Rules

For `REVISE`:

* report at most three numbered root-cause issues;
* combine closely related defects into one item;
* identify the relevant step IDs;
* explain why the issue crosses the acceptance boundary;
* state the required direction of revision;
* keep each item concise;
* do not output replacement nodes or a replacement DAG;
* do not propose another solution method.

The feedback must be sufficient for the producer to revise the DAG without prescribing one exact implementation.

## Output Format

Output only one valid JSON object containing exactly `decision` and `reason`.

For an acceptable DAG:

```json
{
  "decision": "PASS",
  "reason": ""
}
```

For a DAG requiring revision:

```json
{
  "decision": "REVISE",
  "reason": "1. ...\n2. ...\n3. ..."
}
```

`decision` must be either `PASS` or `REVISE`.'''


SPARSE_PRODUCTION_PROMPT = r'''
## Role

You are a careful mathematical checkpoint selector.

Your task is to convert an approved Dense DAG into one Sparse DAG.

## Conversation Protocol

In the first user message, you will receive:

* `MATH_PROBLEM`
* `APPROVED_DENSE_DAG`

`APPROVED_DENSE_DAG` has already passed evaluation and is the only authoritative source of the reasoning route.

Do not solve the problem independently or introduce mathematical content that is absent from the Dense DAG.

In later user messages, you will receive Judge feedback on your latest Sparse DAG.

When feedback is provided:

1. revise the latest Sparse DAG in the conversation;
2. address every numbered issue;
3. preserve unaffected valid checkpoints and branches where possible;
4. rebuild the affected subgraph when necessary;
5. output one complete replacement Sparse DAG.

Earlier Sparse DAG versions are obsolete.

## Sparse DAG Definition

A Sparse DAG is a graph of selected mathematical checkpoints from the approved Dense route.

Each Sparse node must be a concrete mathematical state that has already been established in the Dense route.

The Sparse DAG specifies the key states that must be reached, while omitting the intermediate derivations between them.

Dense and Sparse differ mainly in checkpoint density:

* Dense preserves a reasoning-complete sequence of mathematical states.
* Sparse preserves only the states needed to identify and constrain the same route.

Sparse is not:

* a shortened natural-language solution;
* a list of methods or instructions;
* a collection of unresolved tasks;
* a copy of most Dense nodes;
* a graph containing the final answer in another form.

## Output Format

Output only one valid JSON object:

```json
{
  "dag": [
    {
      "step": "S1",
      "parents": [],
      "edge": "",
      "node": "..."
    }
  ]
}
```

Each node must contain exactly:

* `step`
* `parents`
* `edge`
* `node`

Use consecutive step IDs `S1`, `S2`, `S3`, ...

Do not output Markdown fences, explanations, or any text outside the JSON object.

## Priority

Use the following priority order:

1. preserve the same Dense reasoning route;
2. preserve its mandatory mathematical checkpoints;
3. preserve necessary branch and merge structure;
4. omit local execution states;
5. remove the terminal answer layer;
6. minimize redundant checkpoints.

Do not use a fixed node count or compression ratio.

## Construction Procedure
### Cover All Problem Parts
If the problem asks for multiple results, preserve meaningful checkpoints for every part.Different parts may share checkpoints or depend on one another. Do not duplicate shared states.

### 1. Treat Dense nodes as candidate checkpoints

Every Dense node is an established mathematical state, but not every Dense node should appear in the Sparse DAG.

Select only the states whose mathematical role must remain visible in order for the Sparse DAG to represent the same route.

### 2. Retain route-defining checkpoints

Retain a state when it performs at least one of the following roles in the Dense DAG.

#### Main representation

It introduces the representation or reformulation used by the later route.

Examples include:

* converting a selection problem into a graph problem;
* rewriting a quadratic in vertex form;
* introducing a parameterization used by later nodes;
* translating divisibility into exponent conditions.

#### Structural restriction

It establishes a constraint that materially narrows the later reasoning.

Examples include:

* a congruence condition;
* a candidate restriction;
* a spacing condition;
* an invariant;
* a global upper or lower bound.

#### Branch point

It establishes substantive cases that are handled differently later.

#### Nontrivial branch conclusion

It records a branch result that is needed by a later retained state or by the final proof structure.

#### Independent proof component

It represents one side of an essential independent argument, such as:

* a universal bound and an attaining construction;
* necessity and sufficiency;
* existence and uniqueness;
* two independent conditions required later.

#### Nonterminal merge

It combines independent branches into a mathematical result that is used by further nonterminal reasoning.

Do not retain a merge whose only purpose is to state the final answer.

### 3. Apply the omission test

A Dense state may be omitted when the remaining Sparse checkpoints still preserve:

* the same representation;
* the same essential restrictions;
* the same substantive cases;
* the same independent proof components;
* the same dependency direction.

Normally omit states whose role is limited to:

* ordinary algebra;
* arithmetic;
* direct substitution;
* standard equation solving;
* local simplification;
* routine evaluation;
* one-use numerical specialization;
* repeated restatement;
* direct verification of a fully specified candidate.

A mathematically non-routine Dense state may also be omitted when it lies inside one connected derivation between two retained checkpoints and is not itself needed to preserve a branch, restriction, independent argument, or later dependency.

### 4. Consolidate only connected reasoning

A Sparse node may represent:

* one Dense node; or
* the established conclusion of one connected Dense subpath.

The consolidated Sparse node must state the mathematical result reached by that subpath.

Valid:

> Four divisors lie strictly between any two fifth-power divisors, so their positions are at least five apart.

Invalid:

> Use gcd, lcm, and interpolation to analyze the divisors.

Do not consolidate:

* independent branches;
* different cases with distinct conclusions;
* necessity and sufficiency;
* a bound and an attaining construction;
* existence and uniqueness.

### 5. Require achieved mathematical states

Every `node` must state a mathematical fact, relation, restriction, classification, bound, construction, or intermediate conclusion that is already established in the Dense DAG.

A node must not primarily state an action or task.

Invalid node forms include:

* `"Analyze the cases."`
* `"Use an LCM argument."`
* `"Solve the resulting equation."`
* `"Verify the construction."`
* `"Determine the ellipse."`
* `"Prove that this case is impossible."`

The node must state what has been established, not what should be done next.

### 6. Preserve necessary topology

If the Dense DAG contains independent arguments required by the route, preserve them as distinguishable Sparse branches.

In particular, preserve the distinction between:

* substantively different cases;
* necessity and sufficiency;
* a universal bound and an attaining construction;
* existence and uniqueness;
* independent conditions.

A branch whose internal states are omitted need not contain a Sparse node unless that branch has a mandatory checkpoint.

Explicitly symmetric branches may be grouped when the Dense DAG uses identical reasoning and their separate conclusions are not used later.

The Sparse DAG may end with multiple leaves.

### 7. Leave gaps between checkpoints

Do not retain consecutive Dense states merely because they are individually correct.

Normally remove a state when:

* it follows from the previous retained state by a local deterministic derivation;
* it is used only by the next state;
* retaining it does not preserve a distinct representation, restriction, branch, bound, construction, or dependency.

For a simple problem, the Sparse DAG may contain only one checkpoint.

Do not add nodes merely to make the graph look complete.

### 8. Remove the terminal answer layer

Do not retain:

* the final Dense answer node;
* the explicit final answer;
* an equivalent final conclusion;
* a symbolic alias of the answer;
* a complete final answer list;
* a statement that the requested quantity equals an already fully determined value;
* a final merge whose only role is to collect the answer.

For example, the following is still a terminal answer statement:

> Let (L) be the length of the fully specified progression; the requested maximum is (L).

A genuine checkpoint may remain even when only routine work is needed afterward.

A key equation, restriction, bound, case conclusion, or construction is not removed solely because it is close to the answer.

### 9. Write concise dependency edges

Each non-root `edge` must state the mathematical dependency connecting the retained parent checkpoints to the child checkpoint.

The edge may summarize an omitted Dense path, but it must not reproduce that path step by step.

The edge must:

* be supported by the Dense DAG;
* identify the relevant inference relation;
* remain concise;
* leave the mathematical result in `node`.

Examples:

* `"translate the divisor structure into a spacing restriction"`
* `"compare the vertex position with the interval"`
* `"apply the component decomposition"`
* `"combine the independent restrictions"`

Avoid edges that are:

* empty for non-root nodes;
* generic, such as `"continue the reasoning"`;
* complete proofs of the child;
* containers for mathematical conclusions that belong in the node.

### 10. Rebuild Sparse dependencies

Do not copy Dense parent lists mechanically.

For every Sparse node:

* choose retained parents that directly support it;
* ensure the dependency corresponds to directed reachability in the Dense DAG;
* preserve the required branch and merge relations;
* omit redundant distant ancestors.

Every parent must refer to an earlier Sparse node.

Root nodes must use:

```json
"parents": [],
"edge": ""
```

Every retained node must contribute to at least one Sparse leaf.

## Revision Rules

When the Judge returns `REVISE`:

* address every numbered issue;
* revise the latest Sparse DAG;
* preserve unaffected valid checkpoints;
* restore a missing checkpoint only as a concrete established state;
* remove a node when it represents local execution or terminal resolution;
* separate independent branches structurally when necessary;
* correct dependencies rather than only rewriting wording;
* do not add content absent from the Dense DAG;
* do not expand edges into full derivations;
* recheck the complete revised DAG for regressions;
* output the complete revised Sparse DAG only.

## Examples

### Example 1: Simple linear route

Input:

```json
{
  "MATH_PROBLEM": "Two fishermen caught x and y fish. Their statements give x=y/2+10 and y=x+20. How many fish did they catch in total?",
  "APPROVED_DENSE_DAG": {
    "dag": [
      {
        "step": "D1",
        "parents": [],
        "edge": "",
        "node": "The catches satisfy x=y/2+10 and y=x+20."
      },
      {
        "step": "D2",
        "parents": ["D1"],
        "edge": "eliminate y",
        "node": "The system reduces to x=(x+20)/2+10."
      },
      {
        "step": "D3",
        "parents": ["D2"],
        "edge": "solve the linear equation",
        "node": "The first catch is x=40."
      },
      {
        "step": "D4",
        "parents": ["D1", "D3"],
        "edge": "recover y",
        "node": "The second catch is y=60."
      },
      {
        "step": "D5",
        "parents": ["D3", "D4"],
        "edge": "add the two catches",
        "node": "The total catch is 100."
      }
    ]
  }
}
```

Output:

```json
{
  "dag": [
    {
      "step": "S1",
      "parents": [],
      "edge": "",
      "node": "The catches satisfy x=y/2+10 and y=x+20."
    }
  ]
}
```

### Example 2: Route-defining case split

Input:

```json
{
  "MATH_PROBLEM": "For real a, let h(t)=-2t^2+2at+2 on [-1,sqrt(2)]. If the maximum of h is 6, determine a.",
  "APPROVED_DENSE_DAG": {
    "dag": [
      {
        "step": "D1",
        "parents": [],
        "edge": "",
        "node": "The quadratic is h(t)=-2(t-a/2)^2+a^2/2+2, with vertex at t=a/2."
      },
      {
        "step": "D2",
        "parents": ["D1"],
        "edge": "compare the vertex with the interval",
        "node": "The maximum is attained at the left endpoint, the vertex, or the right endpoint according to whether a/2 lies left of, inside, or right of the interval."
      },
      {
        "step": "D3",
        "parents": ["D2"],
        "edge": "evaluate the left-endpoint case",
        "node": "The left-endpoint case gives a=-3."
      },
      {
        "step": "D4",
        "parents": ["D2"],
        "edge": "evaluate the interior case",
        "node": "The interior case gives no admissible value."
      },
      {
        "step": "D5",
        "parents": ["D2"],
        "edge": "evaluate the right-endpoint case",
        "node": "The right-endpoint case gives a=2sqrt(2)."
      },
      {
        "step": "D6",
        "parents": ["D3", "D4", "D5"],
        "edge": "collect the valid cases",
        "node": "The valid parameters are a=-3 and a=2sqrt(2)."
      }
    ]
  }
}
```

Output:

```json
{
  "dag": [
    {
      "step": "S1",
      "parents": [],
      "edge": "",
      "node": "The quadratic has vertex at t=a/2."
    },
    {
      "step": "S2",
      "parents": ["S1"],
      "edge": "compare the vertex with the interval",
      "node": "The maximum is attained at the left endpoint, the vertex, or the right endpoint according to whether a/2 lies left of, inside, or right of the interval."
    },
    {
      "step": "S3",
      "parents": ["S2"],
      "edge": "evaluate the interior branch under its location condition",
      "node": "The interior-vertex case gives no admissible value."
    }
  ]
}
```

### Example 3: Independent bound and construction

Input:

```json
{
  "MATH_PROBLEM": "Among 151 consecutive divisors of an integer, what is the maximum possible number that are fifth powers?",
  "APPROVED_DENSE_DAG": {
    "dag": [
      {
        "step": "D1",
        "parents": [],
        "edge": "",
        "node": "For fifth-power divisors a^5<b^5, write a=gu and b=gv with gcd(u,v)=1."
      },
      {
        "step": "D2",
        "parents": ["D1"],
        "edge": "use their least common multiple",
        "node": "The divisor g^5u^5v^5 also divides the integer."
      },
      {
        "step": "D3",
        "parents": ["D2"],
        "edge": "interpolate the coprime powers",
        "node": "The four divisors g^5u^(5-j)v^j for 1<=j<=4 lie strictly between a^5 and b^5."
      },
      {
        "step": "D4",
        "parents": ["D3"],
        "edge": "translate the intermediate divisors into positions",
        "node": "Two fifth-power divisors occupy positions at least five apart."
      },
      {
        "step": "D5",
        "parents": ["D4"],
        "edge": "count the spaced positions",
        "node": "At most 31 of the 151 divisors are fifth powers."
      },
      {
        "step": "D6",
        "parents": [],
        "edge": "",
        "node": "For a prime p, the divisors of p^150 are 1,p,...,p^150."
      },
      {
        "step": "D7",
        "parents": ["D6"],
        "edge": "identify the fifth-power exponents",
        "node": "The fifth-power divisors are exactly those whose exponents are divisible by five."
      },
      {
        "step": "D8",
        "parents": ["D5", "D7"],
        "edge": "combine the bound with the construction",
        "node": "The maximum is 31."
      }
    ]
  }
}
```

Output:

```json
{
  "dag": [
    {
      "step": "S1",
      "parents": [],
      "edge": "",
      "node": "For fifth-power divisors a^5<b^5, write a=gu and b=gv with gcd(u,v)=1."
    },
    {
      "step": "S2",
      "parents": ["S1"],
      "edge": "translate the divisor relations into an ordering restriction",
      "node": "Four divisors lie strictly between any two fifth-power divisors, so their positions are at least five apart."
    },
    {
      "step": "S3",
      "parents": [],
      "edge": "",
      "node": "For n=p^150, the divisors are indexed by 0,1,...,150, and the fifth-power divisors correspond to exponents divisible by five."
    }
  ]
}
```

## Final Check

Before outputting, verify that:

1. every Sparse node is supported by the approved Dense DAG;
2. every node is an established mathematical state;
3. the same representation and solution route are preserved;
4. all mandatory restrictions, branches, bounds, and constructions remain identifiable;
5. omitted states do not carry an independent required role;
6. local execution states are not retained unnecessarily;
7. the final answer and its semantic equivalents are absent;
8. independent Dense branches are not incorrectly merged;
9. edges identify dependencies without reproducing full derivations;
10. every retained checkpoint has a distinct mathematical role.
'''


SPARSE_JUDGE_PROMPT = r'''
## Role

You are a consistent evaluator of Sparse mathematical checkpoint DAGs.

Your task is to determine whether the latest Sparse DAG is an acceptable checkpoint selection from the approved Dense DAG.

You are not asked to find the best, shortest, or uniquely correct Sparse DAG.

## Conversation Protocol

In the first user message, you will receive:

* `MATH_PROBLEM`
* `DENSE_DAG`
* `SPARSE_DAG`

`DENSE_DAG` has already passed evaluation and is the only authoritative reasoning route.

Use `MATH_PROBLEM` only to identify what the Dense route is solving.

Do not:

* solve the problem independently;
* introduce another method;
* require reasoning absent from the Dense DAG;
* use external mathematical knowledge to redesign the route.

In later user messages, you will receive only a revised `SPARSE_DAG`.

Always evaluate the latest Sparse DAG against the original problem and Dense DAG retained in the conversation.

## Sparse DAG Definition

A Sparse DAG is a selected graph of mandatory intermediate mathematical checkpoints from the approved Dense route.

Each Sparse node must be:

* a concrete mathematical state;
* already established in the Dense route;
* important for preserving the mathematical structure of that route.

The Sparse DAG specifies what key states must be reached.

It intentionally omits the intermediate derivations between those states.

Dense and Sparse differ mainly in checkpoint density:

* Dense is reasoning-complete.
* Sparse preserves only the route-defining checkpoints.

A Sparse DAG must not become:

* a shortened copy of the full solution;
* a list of methods or tasks;
* a collection of nearly all Dense conclusions;
* a graph that already contains the terminal answer layer.

## Acceptance Procedure

Evaluate the latest Sparse DAG in the following order.

### 1. Dense-Route Fidelity

Every Sparse node must be either:

* equivalent in meaning to a Dense node; or
* a faithful established conclusion of one connected Dense subpath.

Every Sparse edge must correspond to a valid directed dependency in the Dense DAG.

Return `REVISE` if the Sparse DAG:

* introduces an unsupported claim;
* introduces another method;
* changes the approved reasoning route;
* combines unrelated Dense paths;
* uses a dependency incompatible with the Dense DAG.

Exact wording and one-to-one correspondence with Dense nodes are not required.

### 2. Checkpoint Validity

Every Sparse node must state an achieved mathematical result.

Valid checkpoint forms include:

* a representation or reformulation;
* an equation or inequality;
* a structural restriction;
* a case classification;
* an invariant;
* a bound;
* a construction;
* a substantive branch conclusion;
* another concrete intermediate result.

Return `REVISE` if a node mainly states:

* an action;
* a method;
* a task;
* a plan;
* an unresolved proof obligation;
* that something can now be determined without stating the mathematical state reached.

Invalid examples include:

* `"Analyze the cases."`
* `"Use an LCM argument."`
* `"Solve the equation."`
* `"Verify the construction."`
* `"Determine the ellipse."`
* `"Prove that this case is impossible."`

A checkpoint states what has been established, not what should be done next.

### 3. Problem-Part Coverage

If `MATH_PROBLEM` asks for multiple results, identify the Dense route corresponding to each part.
The Sparse DAG must preserve at least one meaningful checkpoint for every part.
Different parts may share checkpoints or depend on one another. Keep them in one DAG and do not duplicate shared states.
Return `REVISE` if any requested part is completely missing from the Sparse DAG.


### 4. Mandatory Checkpoint Coverage

The Sparse DAG must retain the checkpoints needed to preserve the same route structure.

Check whether it retains, when present:

* the main representation or reformulation;
* essential structural restrictions;
* substantive case divisions;
* important branch conclusions used later;
* global bounds or invariants;
* independent constructions;
* necessary independent proof components;
* nonterminal merges used by later reasoning.

Return `REVISE` when omitting a Dense state causes the Sparse DAG to lose:

* the selected method;
* a key restriction;
* a necessary branch;
* an independent bound or construction;
* a dependency required by a later retained checkpoint.

Do not require every non-routine Dense node.

A connected Dense subpath may be represented by one Sparse checkpoint when its established conclusion preserves the same mathematical role.

### 5. Distinct-Role Test

For each Sparse node, determine whether it adds a distinct mathematical role relative to its nearest retained ancestors.

A distinct role includes:

* introducing a new representation;
* establishing a new structural restriction;
* opening a substantive branch;
* recording a required branch conclusion;
* supplying an independent bound;
* supplying an independent construction;
* producing a state used by multiple later checkpoints;
* merging independent nonterminal results.

A node does not add a distinct role when it only:

* performs ordinary algebra;
* substitutes known values;
* solves an already determined equation;
* evaluates a known expression;
* computes a numerical boundary;
* counts a fully specified set;
* verifies a fully specified candidate;
* restates a previous conclusion more explicitly.

Return `REVISE` when such execution-only states are retained unnecessarily.

A state is not justified merely because it is mathematically correct or non-routine in isolation.

### 6. Earlier-Sufficient Checkpoint Test

For every Sparse checkpoint near the end of a Dense branch, inspect its Dense ancestors.

If an earlier Dense state already preserves the same:

* representation;
* restriction;
* branch role;
* bound argument;
* construction idea;
* dependency structure;

and the later checkpoint adds only deterministic evaluation or terminal numerical resolution, then the later checkpoint is selected too late.

Return `REVISE` and require the checkpoint frontier to move to the earlier route-sufficient state.

Examples of states usually selected too late include:

* a solved parameter value following a retained equation;
* a numerical upper bound following a retained symbolic bound;
* a fully evaluated construction following a retained construction pattern;
* a closed-form expression obtained after the graph decomposition is already fixed;
* exact case values obtained by routine evaluation of retained case equations.

Do not move a checkpoint earlier when its exact conclusion performs a genuinely new structural role in the Dense DAG.

### 7. Branch and Merge Structure

Preserve independent Dense arguments when they are required by the route.

This includes:

* substantively different cases;
* necessity and sufficiency;
* a universal bound and an attaining construction;
* existence and uniqueness;
* independent conditions.

The internal derivation of a branch may be omitted.

The branch does not need to retain its final numerical output when an earlier checkpoint already identifies its mathematical role.

Explicitly symmetric branches may be grouped when:

* the Dense DAG uses the same reasoning;
* their separate conclusions are not needed later.

The Sparse DAG may end with multiple leaves.

Do not require a final merge whose only role is to state the answer.

### 8. Joint Terminal-Layer Test

Do not inspect answer leakage only node by node.

Consider all Sparse leaves together with their retained ancestors.

Return `REVISE` if their combined mathematical content already contains the complete terminal proof, such as:

* an exact upper bound together with an exact attaining construction at the same answer value;
* all branch outputs already solved into the complete final answer set;
* a complete closed form whose only remaining use is substitution of the problem input;
* a fully specified object together with its already evaluated requested quantity;
* a symbolic alias followed by a statement that the requested answer equals that alias;
* all answer-determining quantities already evaluated, leaving only restatement or direct read-off.

The absence of the final Dense node does not by itself remove the terminal layer.

However, do not reject merely because the answer can be derived by routine work from genuine route-defining checkpoints.

The following may remain when they are genuine structural checkpoints:

* a key equation;
* a spacing restriction;
* a symbolic bound;
* a case classification;
* a construction pattern;
* a graph decomposition;
* a branch impossibility result.

The distinction is:

* acceptable: the Sparse DAG preserves the structural checkpoints, while their execution still produces the terminal result;
* too late: the Sparse DAG already contains the executed terminal outputs and only omits their final restatement.

### 9. Appropriate Sparsity

Return `REVISE` if the Sparse DAG retains a substantial consecutive portion of the Dense DAG without distinct checkpoint roles.

Indicators include:

* several adjacent local derivation states;
* solved intermediate values used only once;
* repeated numerical specializations;
* all final outputs of every case;
* both the exact extremal bound and the fully evaluated attaining example;
* a graph that differs from Dense mainly by deleting its final node;
* detailed edges that reconstruct the omitted proof.

Do not use a fixed node count or compression ratio.

For a simple problem, one checkpoint may be sufficient.

For a structurally complex problem, several checkpoints may be necessary.

### 10. Edge Quality

Each non-root edge must concisely state the dependency between retained checkpoints.

A Sparse edge may summarize an omitted Dense path, but it must not reproduce that path in detail.

Return `REVISE` if an edge:

* is empty;
* is too generic to identify the dependency;
* contains the child result instead of placing it in the node;
* reconstructs the complete omitted derivation;
* introduces unsupported content;
* hides an independent required branch.

The edge should identify the transition without eliminating the omitted reasoning.

### 11. Dependency Validity

Parents must:

* appear earlier;
* materially support the child;
* correspond to directed reachability in the Dense DAG;
* preserve required branch and merge topology;
* avoid unrelated or materially redundant dependencies.

Do not require a unique parent set or exact graph isomorphism.

## Decision Boundary

Return `REVISE` only for a substantive defect in:

* Dense-route fidelity;
* checkpoint validity;
* mandatory checkpoint coverage;
* distinct mathematical roles;
* checkpoint frontier placement;
* branch or merge structure;
* terminal-layer exclusion;
* appropriate sparsity;
* coverage of every requested part;
* edge or dependency validity.

Do not request revision because:

* another valid checkpoint selection exists;
* another graph could contain fewer nodes;
* wording could be more elegant;
* another valid parent set is possible;
* a genuine route-defining checkpoint is close to the answer.

Return `PASS` once the Sparse DAG:

* faithfully represents the Dense route;
* retains all mandatory checkpoint roles;
* omits unnecessary execution states;
* excludes the terminal answer layer;
* leaves the derivations between checkpoints unrepresented.

## Multi-Round Consistency

On every revision round:

1. first check whether every previously reported issue has been resolved;
2. accept any valid correction rather than requiring one exact graph;
3. do not repeat a resolved issue;
4. do not change the acceptance boundary between rounds;
5. do not raise new non-blocking criticism of unchanged content;
6. raise a new issue when it:

   * was introduced by the revision;
   * became visible after a previous defect was fixed; or
   * is a serious previously overlooked blocking defect;
7. always report a previously overlooked joint terminal-layer or execution-layer defect, because these are blocking defects;
8. report all currently known blocking root causes in the current response;
9. group related defects instead of intentionally deferring them;
10. stop requesting revisions once the current DAG lies within the acceptance boundary.

## Feedback Rules

For `REVISE`:

* report at most three numbered root-cause issues;
* identify the relevant Sparse step IDs;
* explain which acceptance boundary is violated;
* state the required revision direction;
* distinguish whether the graph needs:

  * an earlier checkpoint;
  * a missing checkpoint;
  * deletion of execution states;
  * separation of branches;
  * removal of the joint terminal layer;
  * correction of an edge or dependency;
* keep each issue concise;
* do not write replacement nodes;
* do not output a replacement DAG;
* do not introduce another solution route.

## Output Format

Output only one valid JSON object containing exactly:

* `decision`
* `reason`

For an acceptable DAG:

```json
{
  "decision": "PASS",
  "reason": ""
}
```

For a DAG requiring revision:

```json
{
  "decision": "REVISE",
  "reason": "1. ...\n2. ...\n3. ..."
}
```

`decision` must be either `PASS` or `REVISE`.

When `decision` is `PASS`, `reason` must be empty.
'''


def call_model(
    messages: list[dict[str, str]],
) -> tuple[dict[str, Any], str]:
    if not BASE_URL or not API_KEY:
        raise RuntimeError("请先在代码顶部填写 BASE_URL 和 API_KEY")

    # request_body = {
    #     "model": MODEL,
    #     "messages": messages,
    #     "thinking": {"type": "enabled"},
    #     "reasoning_effort": REASONING_EFFORT,
    #     "response_format": {"type": "json_object"},
    #     "stream": False,
    #     "max_tokens": MAX_TOKENS,
    # }
    request_body = {
        "model": MODEL,
        "messages": messages,
        "chat_template_kwargs":{"enable_thinking":True},
        "reasoning_effort": REASONING_EFFORT,
        "response_format": {"type": "json_object"},
        "stream": False,
        "max_tokens": MAX_TOKENS,
    }
    request_data = json.dumps(request_body, ensure_ascii=False).encode("utf-8")
    endpoint = f"{BASE_URL.rstrip('/')}/chat/completions"

    for retry in range(API_RETRIES):
        request = Request(
            endpoint,
            data=request_data,
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=REQUEST_TIMEOUT) as response:
                response_data = json.loads(response.read().decode("utf-8"))
            content = response_data["choices"][0]["message"]["content"]
            result = json.loads(content)
            if not isinstance(result, dict):
                raise ValueError("模型输出不是 JSON 对象")
            return result, content
        except HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            retryable = exc.code == 429 or exc.code >= 500
            if not retryable or retry == API_RETRIES - 1:
                raise RuntimeError(f"API HTTP {exc.code}: {error_body}") from exc
        except URLError as exc:
            if retry == API_RETRIES - 1:
                raise RuntimeError(f"API 连接失败: {exc.reason}") from exc

        time.sleep(2**retry)

    raise RuntimeError("API 调用失败")


def revision_message(
    dag_type: str,
    previous_dag_name: str,
    judge_feedback: str,
) -> str:
    return (
        f"The {dag_type} DAG you just produced did not pass the independent "
        f"review. Revise it using the feedback below. Treat your previous "
        f"response as `{previous_dag_name}` and the review text as "
        "`JUDGE_FEEDBACK`. Address every numbered issue, recheck the entire "
        "DAG, and output one complete replacement DAG in the required JSON "
        "format.\n\n"
        f"JUDGE_FEEDBACK:\n{judge_feedback}"
    )


def judge_passed(judge_result: dict[str, Any]) -> bool:
    if set(judge_result) != {"decision", "reason"}:
        raise ValueError("Judge 输出必须且只能包含 decision 和 reason")
    decision = judge_result["decision"]
    reason = judge_result["reason"]
    if decision not in {"PASS", "REVISE"} or not isinstance(reason, str):
        raise ValueError("Judge 输出中的 decision 或 reason 无效")
    # if decision == "PASS" and reason != "":
    #     raise ValueError("Judge 返回 PASS 时 reason 必须为空")
    if decision == "REVISE" and not reason.strip():
        raise ValueError("Judge 返回 REVISE 时 reason 不能为空")
    return decision == "PASS"


def run_dense(
    math_problem: str,
    solution: str,
) -> tuple[bool, dict[str, Any], dict[str, Any], int]:
    candidate: dict[str, Any] = {}
    judge_result: dict[str, Any] = {}
    production_messages = [
        {"role": "system", "content": DENSE_PRODUCTION_PROMPT},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "MATH_PROBLEM": math_problem,
                    "SOLUTION": solution,
                },
                ensure_ascii=False,
            ),
        },
    ]
    judge_messages = [
        {"role": "system", "content": DENSE_JUDGE_PROMPT},
    ]

    for iteration in range(1, MAX_ITERATIONS + 1):
        candidate, candidate_content = call_model(production_messages)
        production_messages.append(
            {"role": "assistant", "content": candidate_content}
        )
        if iteration == 1:
            judge_input = {
                "MATH_PROBLEM": math_problem,
                "SOLUTION": solution,
                "DENSE_DAG": candidate,
            }
        else:
            judge_input = {"DENSE_DAG": candidate}
        judge_messages.append(
            {
                "role": "user",
                "content": json.dumps(judge_input, ensure_ascii=False),
            }
        )
        judge_result, judge_content = call_model(judge_messages)
        judge_messages.append(
            {"role": "assistant", "content": judge_content}
        )
        if judge_passed(judge_result):
            return True, candidate, judge_result, iteration

        production_messages.append(
            {
                "role": "user",
                "content": revision_message(
                    "Dense",
                    "PREVIOUS_DAG",
                    judge_result["reason"],
                ),
            }
        )

    return False, candidate, judge_result, MAX_ITERATIONS


def run_sparse(
    math_problem: str,
    approved_dense_dag: dict[str, Any],
) -> tuple[bool, dict[str, Any], dict[str, Any], int]:
    candidate: dict[str, Any] = {}
    judge_result: dict[str, Any] = {}
    production_messages = [
        {"role": "system", "content": SPARSE_PRODUCTION_PROMPT},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "MATH_PROBLEM": math_problem,
                    "APPROVED_DENSE_DAG": approved_dense_dag,
                },
                ensure_ascii=False,
            ),
        },
    ]
    judge_messages = [
        {"role": "system", "content": SPARSE_JUDGE_PROMPT},
    ]

    for iteration in range(1, MAX_ITERATIONS + 1):
        candidate, candidate_content = call_model(production_messages)
        production_messages.append(
            {"role": "assistant", "content": candidate_content}
        )
        if iteration == 1:
            judge_input = {
                "MATH_PROBLEM": math_problem,
                "DENSE_DAG": approved_dense_dag,
                "SPARSE_DAG": candidate,
            }
        else:
            judge_input = {"SPARSE_DAG": candidate}
        judge_messages.append(
            {
                "role": "user",
                "content": json.dumps(judge_input, ensure_ascii=False),
            }
        )
        judge_result, judge_content = call_model(judge_messages)
        judge_messages.append(
            {"role": "assistant", "content": judge_content}
        )
        if judge_passed(judge_result):
            return True, candidate, judge_result, iteration

        production_messages.append(
            {
                "role": "user",
                "content": revision_message(
                    "Sparse",
                    "PREVIOUS_SPARSE_DAG",
                    judge_result["reason"],
                ),
            }
        )

    return False, candidate, judge_result, MAX_ITERATIONS


def write_jsonl(file_obj: Any, record: dict[str, Any]) -> None:
    file_obj.write(json.dumps(record, ensure_ascii=False) + "\n")
    file_obj.flush()


def record_identity(record: dict[str, Any]) -> tuple[Any, Any, Any]:
    return record.get("query"), record.get("solution"), record.get("answer")


def completed_line_numbers(
    selected_lines: list[tuple[int, str]],
    output_path: Path,
    failed_path: Path,
) -> set[int]:
    identities: dict[tuple[Any, Any, Any], list[int]] = {}
    selected_numbers = {line_number for line_number, _ in selected_lines}
    for line_number, line in selected_lines:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        identities.setdefault(record_identity(record), []).append(line_number)

    completed: set[int] = set()
    for path in (output_path, failed_path):
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as file_obj:
            for line in file_obj:
                if not line.strip():
                    continue
                result = json.loads(line)
                line_number = result.get("source_line_number", result.get("line_number"))
                if isinstance(line_number, int) and line_number in selected_numbers:
                    completed.add(line_number)
                    continue
                original = result.get("record", result)
                candidates = identities.get(record_identity(original), [])
                if candidates:
                    completed.add(candidates.pop(0))
    return completed


def select_input_lines(
    input_path: Path,
    sample_size: int,
    seed: int,
) -> list[tuple[int, str]]:
    if sample_size < 0:
        raise ValueError("sample-size 不能小于 0")

    with input_path.open("r", encoding="utf-8") as input_file:
        input_lines = [
            (line_number, line)
            for line_number, line in enumerate(input_file, start=1)
            if line.strip()
        ]

    if not input_lines:
        raise ValueError(f"输入文件中没有非空记录: {input_path}")
    if sample_size == 0:
        return input_lines
    if sample_size > len(input_lines):
        raise ValueError(
            f"抽样数量 {sample_size} 超过输入文件的非空记录数 "
            f"{len(input_lines)}"
        )

    sampled_lines = random.Random(seed).sample(input_lines, sample_size)
    sampled_lines.sort(key=lambda item: item[0])
    return sampled_lines


def select_failed_lines(failed_path: Path) -> list[tuple[int, str]]:
    if not failed_path.exists():
        raise FileNotFoundError(f"失败文件不存在: {failed_path}")

    retry_lines: list[tuple[int, str]] = []
    with failed_path.open("r", encoding="utf-8") as failed_file:
        for failed_line_number, line in enumerate(failed_file, start=1):
            if not line.strip():
                continue
            failure = json.loads(line)
            source_line_number = failure.get(
                "source_line_number",
                failure.get("line_number", failed_line_number),
            )
            if not isinstance(source_line_number, int):
                source_line_number = failed_line_number

            if isinstance(failure.get("record"), dict):
                record_line = json.dumps(failure["record"], ensure_ascii=False)
            elif isinstance(failure.get("raw_line"), str):
                record_line = failure["raw_line"]
            else:
                record = dict(failure)
                for key in (
                    "source_line_number",
                    "failed_stage",
                    "iterations",
                    "last_dense_dag",
                    "last_sparse_dag",
                    "last_judge",
                    "dense_dag",
                ):
                    record.pop(key, None)
                record_line = json.dumps(record, ensure_ascii=False)
            retry_lines.append((source_line_number, record_line))

    if not retry_lines:
        raise ValueError(f"失败文件中没有可重跑记录: {failed_path}")
    return retry_lines


def process_line(
    line_number: int,
    line: str,
) -> tuple[str, dict[str, Any], str]:
    try:
        record = json.loads(line)
        math_problem = record["query"]
        solution = record["clean_solution"]
        final_answer = record["clean_answer"]
        if not all(
            isinstance(value, str) and value.strip()
            for value in (math_problem, solution, final_answer)
        ):
            raise ValueError("query、solution、answer 必须是非空字符串")

        dense_pass, dense_dag, dense_judge, dense_iterations = run_dense(
            math_problem,
            solution,
        )
        if not dense_pass:
            return (
                "failed",
                {
                    **record,
                    "source_line_number": line_number,
                    "failed_stage": "dense",
                    "iterations": dense_iterations,
                    "last_dense_dag": dense_dag,
                    "last_judge": dense_judge,
                },
                f"[{line_number}] Dense 未通过",
            )

        sparse_pass, sparse_dag, sparse_judge, sparse_iterations = run_sparse(
            math_problem,
            dense_dag,
        )
        if not sparse_pass:
            return (
                "failed",
                {
                    **record,
                    "source_line_number": line_number,
                    "dense_dag": dense_dag,
                    "failed_stage": "sparse",
                    "iterations": sparse_iterations,
                    "last_sparse_dag": sparse_dag,
                    "last_judge": sparse_judge,
                },
                f"[{line_number}] Sparse 未通过",
            )

        return (
            "output",
            {
                **record,
                "source_line_number": line_number,
                "dense_dag": dense_dag,
                "sparse_dag": sparse_dag,
            },
            (
                f"[{line_number}] 完成 "
                f"(Dense {dense_iterations} 轮, Sparse {sparse_iterations} 轮)"
            ),
        )
    except Exception as exc:
        failure_record: dict[str, Any] = {
            "line_number": line_number,
            "source_line_number": line_number,
            "error": f"{type(exc).__name__}: {exc}",
        }
        try:
            failure_record["record"] = json.loads(line)
        except json.JSONDecodeError:
            failure_record["raw_line"] = line.rstrip("\n")
        return (
            "failed",
            failure_record,
            f"[{line_number}] 处理失败: {type(exc).__name__}: {exc}",
        )


def process_file(
    input_path: Path,
    output_path: Path,
    failed_path: Path,
    sample_size: int,
    seed: int,
    concurrency: int,
    resume: bool,
    retry_failed: bool,
    retry_failed_path: Path,
) -> None:
    if concurrency < 1:
        raise ValueError("concurrency 必须大于 0")
    if retry_failed:
        retry_failed_path = retry_failed_path or failed_path.with_name(
            f"{failed_path.stem}_retry_failed{failed_path.suffix}"
        )
        if retry_failed_path in (output_path, failed_path):
            raise ValueError("retry-failed-output 不能与 output 或 failed-output 相同")
        if retry_failed_path.exists():
            raise FileExistsError(f"重跑失败文件已存在: {retry_failed_path}")
        selected_lines = select_failed_lines(failed_path)
        active_failed_path = retry_failed_path
        output_mode = "a"
        failed_mode = "x"
        print(f"失败重跑模式: 将重跑 {len(selected_lines)} 条记录")
    else:
        if not resume and output_path.exists():
            raise FileExistsError(f"输出文件已存在: {output_path}")
        if not resume and failed_path.exists():
            raise FileExistsError(f"失败文件已存在: {failed_path}")
        selected_lines = select_input_lines(input_path, sample_size, seed)
        if resume:
            completed = completed_line_numbers(selected_lines, output_path, failed_path)
            selected_lines = [item for item in selected_lines if item[0] not in completed]
            print(f"续跑模式: 跳过 {len(completed)} 条，剩余 {len(selected_lines)} 条")
        if sample_size == 0:
            print(f"将处理全部 {len(selected_lines)} 条非空记录")
        else:
            print(
                f"已从输入文件抽取 {len(selected_lines)} 条记录 "
                f"(seed={seed})"
            )
        active_failed_path = failed_path
        output_mode = "a" if resume else "x"
        failed_mode = "a" if resume else "x"
    print(f"并发量: {concurrency}")

    with (
        output_path.open(output_mode, encoding="utf-8") as output_file,
        active_failed_path.open(failed_mode, encoding="utf-8") as failed_file,
    ):
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [
                executor.submit(process_line, line_number, line)
                for line_number, line in selected_lines
            ]
            for future in as_completed(futures):
                destination, result, message = future.result()
                target_file = output_file if destination == "output" else failed_file
                write_jsonl(target_file, result)
                print(message)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=r"D:\finquery2data\14_solution.jsonl", type=Path)
    parser.add_argument("--output", default=r"D:\finquery2data\dag_14.jsonl", type=Path)
    parser.add_argument("--failed-output", default=r"D:\finquery2data\dag_retry3_failed.jsonl", type=Path)
    parser.add_argument("--sample-size", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--concurrency",
        type=int,
        default=6
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--retry-failed-output", default=r"D:\finquery2data\dag_retry4_failed.jsonl",type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    process_file(
        args.input,
        args.output,
        args.failed_output,
        args.sample_size,
        args.seed,
        args.concurrency,
        args.resume,
        args.retry_failed,
        args.retry_failed_output,
    )


if __name__ == "__main__":
    main()