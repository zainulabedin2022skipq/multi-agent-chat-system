# Multi-Agent Chat System

A sophisticated multi-agent system where a Coordinator orchestrates three specialized agents to answer user questions collaboratively. The system demonstrates clear role separation, inter-agent coordination, structured memory, and adaptive decision-making.

## Architecture Overview

### System Components

```
┌─────────────────┐
│   Coordinator   │ ◄─── User Query
│    (Manager)    │
└─────────┬───────┘
          │
    ┌─────┴─────┐
    │           │
    ▼           ▼
┌─────────┐ ┌─────────┐ ┌─────────┐
│Research │ │Analysis │ │ Memory  │
│ Agent   │ │ Agent   │ │ Agent   │
└─────────┘ └─────────┘ └─────────┘
    │           │           │
    └───────────┼───────────┘
                ▼
        ┌─────────────┐
        │   Memory    │
        │   System    │
        │ (SQLite +   │
        │ Vector DB)  │
        └─────────────┘
```

### Agent Responsibilities

#### 1. Coordinator Agent ("Manager")
- **Primary Role**: Orchestrates the entire system
- **Responsibilities**:
  - Receives and analyzes user queries
  - Determines query complexity and required agents
  - Routes sub-tasks to appropriate worker agents
  - Coordinates dependencies and merges results
  - Maintains conversation context and global state
  - Applies task prioritization and error handling

#### 2. Research Agent
- **Primary Role**: Information retrieval and research
- **Capabilities**:
  - Simulates web search using pre-loaded knowledge base
  - Covers topics: Machine Learning, Neural Networks, Optimization, Transformers, Reinforcement Learning
  - Provides relevance scoring for search results
  - Returns structured findings with confidence scores

#### 3. Analysis Agent  
- **Primary Role**: Data analysis, comparison, and reasoning
- **Capabilities**:
  - Performs effectiveness analysis of techniques/approaches
  - Conducts comparative analysis between multiple items
  - Provides recommendations based on criteria
  - Summarizes complex information into key points
  - Analyzes computational aspects and trade-offs

#### 4. Memory Agent
- **Primary Role**: Persistent knowledge and context management  
- **Capabilities**:
  - Structured storage with SQLite database
  - Vector similarity search for semantic retrieval
  - Keyword-based search functionality
  - Conversation history management
  - Knowledge base with provenance tracking

## Memory System Design

The system implements a three-layer memory architecture:

### 1. Conversation Memory
- **Storage**: SQLite table `conversations`
- **Content**: Full dialogue history with timestamps
- **Schema**: `id, user_query, response, timestamp, metadata`

### 2. Knowledge Base  
- **Storage**: SQLite table `knowledge_base` + Vector Store
- **Content**: Persistent facts and findings with source tracking
- **Schema**: `id, content, topic, source_agent, timestamp, metadata, confidence`
- **Features**: Vector embeddings for semantic similarity search

### 3. Agent State Memory
- **Storage**: SQLite table `agent_states`
- **Content**: Tracks agent accomplishments per task
- **Schema**: `agent_name, task_id, state, timestamp`

### Vector Search Implementation
- **Embedding**: Simple hash-based embedding (100-dimensional)
- **Similarity**: Cosine similarity calculation
- **Search**: Hybrid keyword + vector semantic search
- **Deduplication**: Intelligent result merging

## Sequence Flow

### Simple Query Example
```
User: "What are neural networks?"
│
├─ Coordinator analyzes query → Simple research task
│
├─ Research Agent searches knowledge base
│   └─ Returns: Neural network definitions and types
│
├─ Memory Agent stores findings
│
└─ Coordinator synthesizes response
```

### Complex Query Example  
```
User: "Research transformers, analyze efficiency, summarize trade-offs"
│
├─ Coordinator analyzes → Complex multi-agent task
│
├─ Step 1: Research Agent 
│   └─ Finds transformer architecture information
│
├─ Step 2: Analysis Agent
│   └─ Analyzes computational efficiency of findings
│
├─ Step 3: Memory Agent  
│   └─ Stores research + analysis results
│
└─ Coordinator synthesizes comprehensive response
```

## Installation & Usage

### Prerequisites
- Python 3.9+
- Docker (optional)
- Docker Compose (optional)

### Local Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd multiagent-chat-system
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run interactive session**:
   ```bash
   python multiagent_system.py interactive
   ```

4. **Run test scenarios**:
   ```bash
   python multiagent_system.py test
   ```

### Docker Installation

1. **Build and run with Docker Compose**:
   ```bash
   # Interactive session
   docker-compose up multiagent-system
   
   # Run tests
   docker-compose --profile test up test-runner
   ```

2. **Build and run with Docker directly**:
   ```bash
   # Build image
   docker build -t multiagent-system .
   
   # Run interactive session
   docker run -it -v $(pwd)/outputs:/app/outputs multiagent-system
   
   # Run tests
   docker run -v $(pwd)/outputs:/app/outputs multiagent-system python multiagent_system.py test
   ```

## Test Scenarios

The system includes 5 comprehensive test scenarios that demonstrate different capabilities:

### 1. Simple Query
- **Input**: "What are the main types of neural networks?"
- **Tests**: Basic research functionality
- **Expected**: Single-agent research response

### 2. Complex Query  
- **Input**: "Research transformer architectures, analyze their computational efficiency, and summarize key trade-offs."
- **Tests**: Multi-agent coordination, research → analysis → synthesis
- **Expected**: Research findings + efficiency analysis + trade-off summary

### 3. Memory Test
- **Input**: "What did we discuss about neural networks earlier?"  
- **Tests**: Memory retrieval from previous conversations
- **Expected**: Context-aware response referencing prior discussions

### 4. Multi-step Query
- **Input**: "Find recent papers on reinforcement learning, analyze their methodologies, and identify common challenges."
- **Tests**: Sequential task decomposition and coordination
- **Expected**: Research findings + methodology analysis + challenge identification

### 5. Collaborative Query
- **Input**: "Compare two machine-learning approaches and recommend which is better for our use case."
- **Tests**: Comparative analysis and recommendation generation
- **Expected**: Detailed comparison + contextual recommendation

## Output Structure

All test outputs are saved in the `outputs/` directory:
- `simple_query.txt` - Simple research scenario
- `complex_query.txt` - Multi-agent coordination scenario  
- `memory_test.txt` - Memory retrieval scenario
- `multi_step.txt` - Sequential processing scenario
- `collaborative.txt` - Comparative analysis scenario

Each output file contains:
- Original query and timestamp
- Complete system response
- Execution details (timing, complexity, agents used)
- Step-by-step execution plan
- Memory usage indicators

## Key Features

### ✅ Agent Communication & Coordination
- **Message Format**: Structured `AgentMessage` objects with metadata
- **Routing**: Coordinator sequences calls based on dependencies  
- **Collaboration**: Multiple agents can work together on single queries
- **Error Handling**: Graceful degradation and retry strategies