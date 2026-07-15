# MemoryArena memory-system interface (verified against third_party/MemoryArena)

Any memory system is a plain Python class (no ABC) registered by name in
`memory/server.py`'s `MEMORY_FACTORIES: Dict[str, Callable[..., Any]]`. It must
implement:

    def add_chunk(self, chunk: str) -> Any
    def wrap_user_prompt(self, prompt: str) -> str

`memory/server.py` is a FastAPI app; `memory/client.py`'s `MemoryClient` talks
to it over HTTP:

    class MemoryClient:
        def __init__(self, user_id: str, memory_system_name: str = "mirix",
                     base_url: str = "http://0.0.0.0:8000", ...)
        def add(self, chunk: str) -> dict            # POST /memory/add
        def wrap_user_prompt(self, question: str) -> str  # POST /memory/wrap_user_prompt

Agent-side call flow (`run_shopping.py::run_episode`, `agent/webshop.py`):
on turn 1, `memory.wrap_user_prompt(observation)` injects retrieved context
into the prompt; after each turn (or at episode end), `memory.add(entry)`
writes a formatted Step/Instruction/Action/Observation/Done chunk.

Reference (simplest existing implementation, our template):
`third_party/MemoryArena/memory/memory_systems/rag.py` — `RAGMemorySystem`.
 