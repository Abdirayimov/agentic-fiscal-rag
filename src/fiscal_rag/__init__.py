"""agentic-fiscal-rag.

Agentic retrieval-augmented generation over fiscal/tax legislation.

Two responsibilities are kept strictly separate:

* **Knowledge** — hybrid retrieval (BGE-M3 dense + sparse) over an
  article-level index, plus a deterministic, test-covered compute layer.
* **Decision** — an RL policy that learns *when* to retrieve, compute,
  answer, or escalate. The policy never invents a number; it only chooses
  *which* rule to apply and *when*.

Every answer is reproducible and carries an audit trail. The whole system
is disk-based: no database server.
"""

__version__ = "0.1.0"
