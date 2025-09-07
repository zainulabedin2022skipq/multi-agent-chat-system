# Multi-Agent Chat System Implementation
# This is a comprehensive implementation of the multi-agent system as specified

import json
import logging
import sqlite3
import numpy as np
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
import uuid
import os
import sys
from pathlib import Path

# Verify SQLite3 is available
try:
    sqlite3.connect(':memory:').close()
    print(f"SQLite3 version: {sqlite3.sqlite_version}")
except Exception as e:
    print(f"SQLite3 error: {e}")
    sys.exit(1)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class AgentMessage:
    """Structured message format for inter-agent communication"""
    id: str
    sender: str
    recipient: str
    message_type: str
    content: Dict[str, Any]
    timestamp: datetime
    confidence: float = 1.0


@dataclass
class MemoryRecord:
    """Structured memory record"""
    id: str
    content: str
    topic: str
    source_agent: str
    timestamp: datetime
    metadata: Dict[str, Any]
    confidence: float
    embedding: Optional[List[float]] = None


class VectorStore:
    """Simple in-memory vector store for similarity search"""

    def __init__(self):
        self.vectors = []
        self.records = []

    def add(self, record: MemoryRecord, embedding: List[float]):
        """Add a record with its embedding"""
        record.embedding = embedding
        self.vectors.append(np.array(embedding))
        self.records.append(record)

    def search(self, query_embedding: List[float], top_k: int = 5) -> List[Tuple[MemoryRecord, float]]:
        """Search for similar records"""
        if not self.vectors:
            return []

        query_vec = np.array(query_embedding)
        similarities = []

        for i, vec in enumerate(self.vectors):
            similarity = np.dot(query_vec, vec) / (np.linalg.norm(query_vec) * np.linalg.norm(vec))
            similarities.append((self.records[i], similarity))

        # Sort by similarity score (descending)
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]


class SimpleEmbedding:
    """Simple embedding generator for demonstration purposes"""

    @staticmethod
    def get_embedding(text: str) -> List[float]:
        """Generate a simple hash-based embedding"""
        # This is a simplified embedding for demonstration
        # In a real implementation, you'd use a proper embedding model
        words = text.lower().split()
        embedding = [0.0] * 100  # 100-dimensional embedding

        for word in words:
            hash_val = hash(word) % 100
            embedding[hash_val] += 1.0

        # Normalize
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = [x / norm for x in embedding]

        return embedding


class BaseAgent(ABC):
    """Base class for all agents"""

    def __init__(self, name: str):
        self.name = name
        self.logger = logging.getLogger(f"Agent.{name}")

    @abstractmethod
    def process(self, message: AgentMessage) -> AgentMessage:
        """Process an incoming message and return a response"""
        pass

    def create_response(self, original_message: AgentMessage, content: Dict[str, Any],
                        confidence: float = 1.0) -> AgentMessage:
        """Create a standardized response message"""
        return AgentMessage(
            id=str(uuid.uuid4()),
            sender=self.name,
            recipient=original_message.sender,
            message_type=f"{original_message.message_type}_response",
            content=content,
            timestamp=datetime.now(),
            confidence=confidence
        )


class MemoryAgent(BaseAgent):
    """Agent responsible for memory management and retrieval"""

    def __init__(self):
        super().__init__("MemoryAgent")
        self.db_path = "memory.db"
        self.vector_store = VectorStore()
        self.embedding_generator = SimpleEmbedding()
        self._init_database()

    def _init_database(self):
        """Initialize SQLite database for structured storage"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Conversation history table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                user_query TEXT,
                response TEXT,
                timestamp TEXT,
                metadata TEXT
            )
        ''')

        # Knowledge base table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS knowledge_base (
                id TEXT PRIMARY KEY,
                content TEXT,
                topic TEXT,
                source_agent TEXT,
                timestamp TEXT,
                metadata TEXT,
                confidence REAL
            )
        ''')

        # Agent state table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS agent_states (
                agent_name TEXT,
                task_id TEXT,
                state TEXT,
                timestamp TEXT,
                PRIMARY KEY (agent_name, task_id)
            )
        ''')

        conn.commit()
        conn.close()

    def process(self, message: AgentMessage) -> AgentMessage:
        """Process memory-related requests"""
        self.logger.info(f"Processing {message.message_type} request")

        if message.message_type == "store_knowledge":
            return self._store_knowledge(message)
        elif message.message_type == "search_memory":
            return self._search_memory(message)
        elif message.message_type == "store_conversation":
            return self._store_conversation(message)
        elif message.message_type == "get_context":
            return self._get_context(message)
        else:
            return self.create_response(message, {"error": f"Unknown message type: {message.message_type}"}, 0.0)

    def _store_knowledge(self, message: AgentMessage) -> AgentMessage:
        """Store knowledge in the knowledge base"""
        try:
            content = message.content
            record = MemoryRecord(
                id=str(uuid.uuid4()),
                content=content["content"],
                topic=content.get("topic", "general"),
                source_agent=content.get("source_agent", message.sender),
                timestamp=datetime.now(),
                metadata=content.get("metadata", {}),
                confidence=content.get("confidence", 0.8)
            )

            # Generate embedding and add to vector store
            embedding = self.embedding_generator.get_embedding(record.content)
            self.vector_store.add(record, embedding)

            # Store in database
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO knowledge_base (id, content, topic, source_agent, timestamp, metadata, confidence)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (record.id, record.content, record.topic, record.source_agent,
                  record.timestamp.isoformat(), json.dumps(record.metadata), record.confidence))
            conn.commit()
            conn.close()

            return self.create_response(message, {"status": "stored", "record_id": record.id})

        except Exception as e:
            self.logger.error(f"Error storing knowledge: {e}")
            return self.create_response(message, {"error": str(e)}, 0.0)

    def _search_memory(self, message: AgentMessage) -> AgentMessage:
        """Search memory using keywords and vector similarity"""
        try:
            query = message.content.get("query", "")
            search_type = message.content.get("type", "both")  # keywords, vector, or both

            results = []

            if search_type in ["keywords", "both"]:
                # Keyword search in database
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                cursor.execute('''
                    SELECT * FROM knowledge_base 
                    WHERE content LIKE ? OR topic LIKE ?
                    ORDER BY timestamp DESC LIMIT 10
                ''', (f'%{query}%', f'%{query}%'))

                keyword_results = cursor.fetchall()
                conn.close()

                for row in keyword_results:
                    results.append({
                        "id": row[0],
                        "content": row[1],
                        "topic": row[2],
                        "source_agent": row[3],
                        "timestamp": row[4],
                        "confidence": row[6],
                        "match_type": "keyword"
                    })

            if search_type in ["vector", "both"]:
                # Vector similarity search
                query_embedding = self.embedding_generator.get_embedding(query)
                similar_records = self.vector_store.search(query_embedding, top_k=5)

                for record, similarity in similar_records:
                    if similarity > 0.1:  # Threshold for relevance
                        results.append({
                            "id": record.id,
                            "content": record.content,
                            "topic": record.topic,
                            "source_agent": record.source_agent,
                            "timestamp": record.timestamp.isoformat(),
                            "confidence": record.confidence,
                            "similarity": similarity,
                            "match_type": "vector"
                        })

            # Remove duplicates and sort by relevance
            unique_results = {}
            for result in results:
                if result["id"] not in unique_results:
                    unique_results[result["id"]] = result
                elif "similarity" in result:
                    # Prefer vector matches with similarity scores
                    unique_results[result["id"]] = result

            final_results = list(unique_results.values())
            final_results.sort(key=lambda x: x.get("similarity", 0.0), reverse=True)

            return self.create_response(message, {
                "results": final_results[:5],  # Return top 5 results
                "query": query,
                "total_found": len(final_results)
            })

        except Exception as e:
            self.logger.error(f"Error searching memory: {e}")
            return self.create_response(message, {"error": str(e)}, 0.0)

    def _store_conversation(self, message: AgentMessage) -> AgentMessage:
        """Store conversation history"""
        try:
            content = message.content
            conv_id = str(uuid.uuid4())

            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO conversations (id, user_query, response, timestamp, metadata)
                VALUES (?, ?, ?, ?, ?)
            ''', (conv_id, content.get("user_query", ""), content.get("response", ""),
                  datetime.now().isoformat(), json.dumps(content.get("metadata", {}))))
            conn.commit()
            conn.close()

            return self.create_response(message, {"status": "stored", "conversation_id": conv_id})

        except Exception as e:
            self.logger.error(f"Error storing conversation: {e}")
            return self.create_response(message, {"error": str(e)}, 0.0)

    def _get_context(self, message: AgentMessage) -> AgentMessage:
        """Get conversation context"""
        try:
            limit = message.content.get("limit", 5)

            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('''
                SELECT * FROM conversations 
                ORDER BY timestamp DESC LIMIT ?
            ''', (limit,))

            conversations = cursor.fetchall()
            conn.close()

            context = []
            for conv in conversations:
                context.append({
                    "id": conv[0],
                    "user_query": conv[1],
                    "response": conv[2],
                    "timestamp": conv[3]
                })

            return self.create_response(message, {"context": context})

        except Exception as e:
            self.logger.error(f"Error getting context: {e}")
            return self.create_response(message, {"error": str(e)}, 0.0)


class ResearchAgent(BaseAgent):
    """Agent responsible for information retrieval and research"""

    def __init__(self):
        super().__init__("ResearchAgent")
        self.knowledge_base = self._init_knowledge_base()

    def _init_knowledge_base(self) -> Dict[str, List[str]]:
        """Initialize a mock knowledge base for research simulation"""
        return {
            "machine_learning": [
                "Machine learning is a subset of AI that enables systems to learn from data.",
                "Common ML algorithms include linear regression, decision trees, and neural networks.",
                "Supervised learning uses labeled data, while unsupervised learning finds patterns in unlabeled data.",
                "Deep learning uses neural networks with multiple layers for complex pattern recognition."
            ],
            "neural_networks": [
                "Neural networks are computing systems inspired by biological neural networks.",
                "Main types include feedforward, recurrent (RNN), and convolutional (CNN) networks.",
                "Feedforward networks process information in one direction from input to output.",
                "RNNs can process sequences by maintaining hidden states across time steps.",
                "CNNs are particularly effective for image processing tasks."
            ],
            "optimization": [
                "Gradient descent is a fundamental optimization algorithm for machine learning.",
                "Adam optimizer combines benefits of AdaGrad and RMSprop algorithms.",
                "Stochastic gradient descent (SGD) updates parameters using random samples.",
                "Learning rate scheduling can improve convergence stability.",
                "Batch normalization helps stabilize training in deep networks."
            ],
            "transformers": [
                "Transformer architectures revolutionized natural language processing.",
                "Self-attention mechanism allows models to focus on relevant parts of input.",
                "BERT uses bidirectional encoding for better context understanding.",
                "GPT models use autoregressive generation for text completion.",
                "Vision transformers adapt transformer architecture for image processing."
            ],
            "reinforcement_learning": [
                "Reinforcement learning trains agents through reward and punishment signals.",
                "Q-learning is a model-free algorithm that learns action-value functions.",
                "Policy gradient methods directly optimize the policy function.",
                "Actor-critic methods combine value-based and policy-based approaches.",
                "Deep Q-Networks (DQN) combine Q-learning with deep neural networks."
            ]
        }

    def process(self, message: AgentMessage) -> AgentMessage:
        """Process research requests"""
        self.logger.info(f"Processing research request: {message.content.get('query', '')}")

        if message.message_type == "research_query":
            return self._conduct_research(message)
        else:
            return self.create_response(message, {"error": f"Unknown message type: {message.message_type}"}, 0.0)

    def _conduct_research(self, message: AgentMessage) -> AgentMessage:
        """Conduct research based on the query"""
        try:
            query = message.content.get("query", "").lower()
            findings = []
            confidence = 0.0

            # Search through knowledge base
            for topic, facts in self.knowledge_base.items():
                if any(keyword in query for keyword in topic.split('_')):
                    for fact in facts:
                        if any(word in fact.lower() for word in query.split()):
                            findings.append({
                                "topic": topic,
                                "content": fact,
                                "relevance": self._calculate_relevance(query, fact)
                            })

            # Also check for broader matches
            for topic, facts in self.knowledge_base.items():
                for fact in facts:
                    relevance = self._calculate_relevance(query, fact)
                    if relevance > 0.3 and not any(f["content"] == fact for f in findings):
                        findings.append({
                            "topic": topic,
                            "content": fact,
                            "relevance": relevance
                        })

            # Sort by relevance and take top results
            findings.sort(key=lambda x: x["relevance"], reverse=True)
            findings = findings[:10]  # Top 10 most relevant findings

            if findings:
                confidence = max(0.7, sum(f["relevance"] for f in findings) / len(findings))

            result = {
                "query": query,
                "findings": findings,
                "total_found": len(findings),
                "search_topics": list(self.knowledge_base.keys())
            }

            return self.create_response(message, result, confidence)

        except Exception as e:
            self.logger.error(f"Error conducting research: {e}")
            return self.create_response(message, {"error": str(e)}, 0.0)

    def _calculate_relevance(self, query: str, text: str) -> float:
        """Calculate relevance score between query and text"""
        query_words = set(query.lower().split())
        text_words = set(text.lower().split())

        if not query_words:
            return 0.0

        # Calculate Jaccard similarity
        intersection = query_words.intersection(text_words)
        union = query_words.union(text_words)

        return len(intersection) / len(union) if union else 0.0


class AnalysisAgent(BaseAgent):
    """Agent responsible for analysis, comparison, and reasoning"""

    def __init__(self):
        super().__init__("AnalysisAgent")

    def process(self, message: AgentMessage) -> AgentMessage:
        """Process analysis requests"""
        self.logger.info(f"Processing analysis request: {message.message_type}")

        if message.message_type == "analyze_data":
            return self._analyze_data(message)
        elif message.message_type == "compare_items":
            return self._compare_items(message)
        elif message.message_type == "summarize":
            return self._summarize(message)
        else:
            return self.create_response(message, {"error": f"Unknown message type: {message.message_type}"}, 0.0)

    def _analyze_data(self, message: AgentMessage) -> AgentMessage:
        """Analyze provided data and extract insights"""
        try:
            data = message.content.get("data", [])
            analysis_type = message.content.get("type", "general")

            if not data:
                return self.create_response(message, {"error": "No data provided for analysis"}, 0.0)

            insights = []
            confidence = 0.8

            if analysis_type == "effectiveness" or "effective" in str(data).lower():
                insights = self._analyze_effectiveness(data)
            elif analysis_type == "comparison" or "compare" in str(data).lower():
                insights = self._perform_comparison_analysis(data)
            elif analysis_type == "computational" or "computation" in str(data).lower():
                insights = self._analyze_computational_aspects(data)
            else:
                insights = self._general_analysis(data)

            result = {
                "analysis_type": analysis_type,
                "insights": insights,
                "data_summary": f"Analyzed {len(data)} items" if isinstance(data, list) else "Analyzed provided data",
                "methodology": "Pattern analysis and comparative evaluation"
            }

            return self.create_response(message, result, confidence)

        except Exception as e:
            self.logger.error(f"Error in data analysis: {e}")
            return self.create_response(message, {"error": str(e)}, 0.0)

    def _analyze_effectiveness(self, data: List[Dict]) -> List[str]:
        """Analyze effectiveness of different approaches or techniques"""
        insights = []

        # Extract techniques and their characteristics
        techniques = []
        for item in data:
            if isinstance(item, dict):
                content = item.get("content", "")
                topic = item.get("topic", "")
            else:
                content = str(item)
                topic = ""

            if any(term in content.lower() for term in ["gradient descent", "adam", "sgd"]):
                techniques.append("optimization_algorithms")
            elif any(term in content.lower() for term in ["transformer", "bert", "gpt"]):
                techniques.append("transformer_models")
            elif any(term in content.lower() for term in ["cnn", "rnn", "neural network"]):
                techniques.append("neural_architectures")

        if "optimization_algorithms" in techniques:
            insights.extend([
                "Adam optimizer generally provides faster convergence than basic SGD",
                "Gradient descent effectiveness depends heavily on learning rate tuning",
                "Stochastic methods offer better generalization despite noisier training"
            ])

        if "transformer_models" in techniques:
            insights.extend([
                "Transformers excel at capturing long-range dependencies in sequences",
                "Self-attention mechanism provides interpretable attention patterns",
                "Computational complexity scales quadratically with sequence length"
            ])

        if "neural_architectures" in techniques:
            insights.extend([
                "CNNs are most effective for spatial data like images",
                "RNNs handle sequential data but suffer from vanishing gradients",
                "Architecture choice should align with data structure and task requirements"
            ])

        if not insights:
            insights = [
                "Analysis requires more specific data about techniques or approaches",
                "Effectiveness evaluation depends on specific use cases and metrics",
                "Consider factors like accuracy, computational cost, and interpretability"
            ]

        return insights[:5]  # Return top 5 insights

    def _analyze_computational_aspects(self, data: List[Dict]) -> List[str]:
        """Analyze computational efficiency and trade-offs"""
        insights = [
            "Computational efficiency varies significantly across different architectures",
            "Memory requirements scale with model complexity and batch size",
            "Training time is often the limiting factor in large-scale applications",
            "Inference speed is crucial for real-time applications",
            "Trade-offs exist between model accuracy and computational resources"
        ]

        # Look for specific computational mentions in data
        computational_keywords = ["efficiency", "speed", "memory", "computational", "performance"]
        relevant_insights = []

        for item in data:
            content = str(item).lower()
            if any(keyword in content for keyword in computational_keywords):
                if "transformer" in content:
                    relevant_insights.append("Transformers have O(n²) complexity but offer parallelization benefits")
                elif "cnn" in content:
                    relevant_insights.append("CNNs are computationally efficient due to parameter sharing")
                elif "rnn" in content:
                    relevant_insights.append("RNNs process sequentially, limiting parallelization opportunities")

        return relevant_insights[:3] + insights[:2] if relevant_insights else insights[:5]

    def _perform_comparison_analysis(self, data: List[Dict]) -> List[str]:
        """Perform comparative analysis of different approaches"""
        insights = []

        # Identify what's being compared
        topics = set()
        for item in data:
            if isinstance(item, dict):
                topic = item.get("topic", "")
                if topic:
                    topics.add(topic)

        if len(topics) >= 2:
            insights.append(f"Comparison analysis across {len(topics)} different areas: {', '.join(topics)}")

        # Generate comparative insights
        insights.extend([
            "Each approach has distinct advantages and limitations",
            "Performance varies based on specific use case requirements",
            "Consider both quantitative metrics and qualitative factors",
            "Resource constraints often determine the optimal choice",
            "Hybrid approaches may combine benefits of multiple methods"
        ])

        return insights[:5]

    def _general_analysis(self, data: List[Dict]) -> List[str]:
        """Perform general analysis on the provided data"""
        insights = [
            f"Dataset contains {len(data)} items for analysis",
            "Analysis reveals patterns in the provided information",
            "Key themes emerge from the data structure and content",
            "Relationships exist between different data elements",
            "Further domain-specific analysis could yield deeper insights"
        ]

        return insights

    def _compare_items(self, message: AgentMessage) -> AgentMessage:
        """Compare multiple items or approaches"""
        try:
            items = message.content.get("items", [])
            comparison_criteria = message.content.get("criteria", ["effectiveness", "complexity", "applicability"])

            if len(items) < 2:
                return self.create_response(message, {"error": "Need at least 2 items to compare"}, 0.0)

            comparisons = []
            for i, item1 in enumerate(items):
                for j, item2 in enumerate(items[i + 1:], i + 1):
                    comparison = self._create_comparison(item1, item2, comparison_criteria)
                    comparisons.append(comparison)

            # Synthesize overall recommendation
            recommendation = self._generate_recommendation(items, comparisons)

            result = {
                "items_compared": len(items),
                "comparison_criteria": comparison_criteria,
                "detailed_comparisons": comparisons,
                "recommendation": recommendation,
                "confidence_factors": ["Based on available data", "Domain knowledge applied",
                                       "Multiple criteria considered"]
            }

            return self.create_response(message, result, 0.85)

        except Exception as e:
            self.logger.error(f"Error in comparison: {e}")
            return self.create_response(message, {"error": str(e)}, 0.0)

    def _create_comparison(self, item1: Dict, item2: Dict, criteria: List[str]) -> Dict:
        """Create a detailed comparison between two items"""
        comparison = {
            "item1": item1.get("content", str(item1))[:100] + "...",
            "item2": item2.get("content", str(item2))[:100] + "...",
            "criteria_analysis": {}
        }

        for criterion in criteria:
            if criterion == "effectiveness":
                comparison["criteria_analysis"][criterion] = "Both approaches have proven effective in their domains"
            elif criterion == "complexity":
                comparison["criteria_analysis"][criterion] = "Complexity varies based on implementation requirements"
            elif criterion == "applicability":
                comparison["criteria_analysis"][criterion] = "Applicability depends on specific use case context"
            else:
                comparison["criteria_analysis"][
                    criterion] = f"Analysis of {criterion} requires domain-specific evaluation"

        return comparison

    def _generate_recommendation(self, items: List[Dict], comparisons: List[Dict]) -> Dict:
        """Generate a recommendation based on the analysis"""
        return {
            "recommended_approach": "Hybrid or context-dependent selection",
            "reasoning": "Optimal choice depends on specific requirements, constraints, and objectives",
            "factors_to_consider": [
                "Available computational resources",
                "Required accuracy and performance metrics",
                "Implementation timeline and complexity",
                "Maintenance and scalability requirements"
            ],
            "next_steps": [
                "Define specific success metrics for your use case",
                "Prototype multiple approaches if resources allow",
                "Consider long-term maintenance and evolution needs"
            ]
        }

    def _summarize(self, message: AgentMessage) -> AgentMessage:
        """Summarize provided information"""
        try:
            content = message.content.get("content", [])
            max_points = message.content.get("max_points", 5)

            if not content:
                return self.create_response(message, {"error": "No content provided to summarize"}, 0.0)

            # Extract key points
            key_points = []
            topics = set()

            for item in content:
                if isinstance(item, dict):
                    text = item.get("content", "")
                    topic = item.get("topic", "general")
                    topics.add(topic)

                    # Extract meaningful sentences
                    sentences = text.split('.')
                    for sentence in sentences[:2]:  # Take first 2 sentences from each item
                        if len(sentence.strip()) > 20:
                            key_points.append(sentence.strip())
                else:
                    text = str(item)
                    if len(text.strip()) > 20:
                        key_points.append(text.strip()[:200])

            # Remove duplicates and limit to max_points
            unique_points = list(dict.fromkeys(key_points))[:max_points]

            summary = {
                "key_points": unique_points,
                "topics_covered": list(topics),
                "total_items_processed": len(content),
                "summary_length": len(unique_points)
            }

            return self.create_response(message, summary, 0.9)

        except Exception as e:
            self.logger.error(f"Error in summarization: {e}")
            return self.create_response(message, {"error": str(e)}, 0.0)


class Coordinator(BaseAgent):
    """Coordinator agent that orchestrates the multi-agent system"""

    def __init__(self):
        super().__init__("Coordinator")
        self.research_agent = ResearchAgent()
        self.analysis_agent = AnalysisAgent()
        self.memory_agent = MemoryAgent()
        self.conversation_history = []
        self.task_queue = []

    def process(self, message: AgentMessage) -> AgentMessage:
        """Process coordination requests (required by BaseAgent)"""
        self.logger.info(f"Processing coordination request: {message.message_type}")

        if message.message_type == "user_query":
            result = self.process_user_query(message.content.get("query", ""))
            return self.create_response(message, result)
        else:
            return self.create_response(message, {"error": f"Unknown message type: {message.message_type}"}, 0.0)

    def process_user_query(self, user_query: str) -> Dict[str, Any]:
        """Main entry point for processing user queries"""
        self.logger.info(f"Processing user query: {user_query}")

        try:
            # Analyze query complexity and determine required agents
            query_analysis = self._analyze_query_complexity(user_query)

            # Check memory for relevant previous work
            memory_context = self._get_memory_context(user_query)

            # Plan execution sequence
            execution_plan = self._create_execution_plan(user_query, query_analysis, memory_context)

            # Execute the plan
            result = self._execute_plan(execution_plan, user_query)

            # Store the conversation
            self._store_conversation(user_query, result)

            return {
                "user_query": user_query,
                "result": result,
                "execution_plan": execution_plan,
                "query_analysis": query_analysis,
                "memory_used": len(memory_context.get("results", [])) > 0
            }

        except Exception as e:
            self.logger.error(f"Error processing user query: {e}")
            return {
                "user_query": user_query,
                "error": str(e),
                "result": "I encountered an error while processing your query. Please try rephrasing your question."
            }

    def _analyze_query_complexity(self, query: str) -> Dict[str, Any]:
        """Analyze the complexity of the user query"""
        query_lower = query.lower()

        analysis = {
            "complexity": "simple",
            "required_agents": [],
            "task_type": "unknown",
            "keywords": query_lower.split()
        }

        # Determine task type and complexity
        research_indicators = ["find", "research", "search", "what are", "tell me about", "information about"]
        analysis_indicators = ["analyze", "compare", "which is better", "effectiveness", "trade-offs", "summarize"]
        memory_indicators = ["what did we", "earlier", "previous", "before", "remember"]

        needs_research = any(indicator in query_lower for indicator in research_indicators)
        needs_analysis = any(indicator in query_lower for indicator in analysis_indicators)
        needs_memory = any(indicator in query_lower for indicator in memory_indicators)

        # Determine complexity
        complexity_factors = 0
        if needs_research:
            complexity_factors += 1
            analysis["required_agents"].append("research")
        if needs_analysis:
            complexity_factors += 1
            analysis["required_agents"].append("analysis")
        if needs_memory:
            complexity_factors += 1
            analysis["required_agents"].append("memory")

        # Multi-step indicators
        multi_step_indicators = ["and then", "after that", "also", "additionally", "furthermore"]
        if any(indicator in query_lower for indicator in multi_step_indicators):
            complexity_factors += 1

        # Set complexity level
        if complexity_factors == 0:
            analysis["complexity"] = "simple"
            analysis["required_agents"] = ["research"]  # Default to research for simple queries
        elif complexity_factors == 1:
            analysis["complexity"] = "moderate"
        else:
            analysis["complexity"] = "complex"

        # Determine primary task type
        if needs_memory:
            analysis["task_type"] = "memory_retrieval"
        elif needs_analysis and needs_research:
            analysis["task_type"] = "research_and_analysis"
        elif needs_analysis:
            analysis["task_type"] = "analysis"
        elif needs_research:
            analysis["task_type"] = "research"
        else:
            analysis["task_type"] = "general_query"
            analysis["required_agents"] = ["research"]

        return analysis

    def _get_memory_context(self, query: str) -> Dict[str, Any]:
        """Get relevant context from memory"""
        try:
            memory_message = AgentMessage(
                id=str(uuid.uuid4()),
                sender="Coordinator",
                recipient="MemoryAgent",
                message_type="search_memory",
                content={"query": query, "type": "both"},
                timestamp=datetime.now()
            )

            response = self.memory_agent.process(memory_message)
            return response.content

        except Exception as e:
            self.logger.error(f"Error getting memory context: {e}")
            return {"results": [], "error": str(e)}

    def _create_execution_plan(self, query: str, query_analysis: Dict, memory_context: Dict) -> List[Dict]:
        """Create an execution plan based on query analysis"""
        plan = []
        required_agents = query_analysis["required_agents"]

        # Check if we can answer from memory
        memory_results = memory_context.get("results", [])
        if memory_results and query_analysis["task_type"] == "memory_retrieval":
            plan.append({
                "step": 1,
                "agent": "memory",
                "action": "retrieve_context",
                "description": "Retrieve information from previous conversations"
            })
            return plan

        step = 1

        # Research step (if needed)
        if "research" in required_agents:
            plan.append({
                "step": step,
                "agent": "research",
                "action": "conduct_research",
                "description": f"Research information about: {query}",
                "depends_on": []
            })
            step += 1

        # Analysis step (if needed)
        if "analysis" in required_agents:
            depends_on = []
            if "research" in required_agents:
                depends_on.append(step - 1)

            if "compare" in query.lower() or "which is better" in query.lower():
                action = "compare_approaches"
            elif "analyze" in query.lower() or "effectiveness" in query.lower():
                action = "analyze_effectiveness"
            elif "summarize" in query.lower():
                action = "summarize_findings"
            else:
                action = "general_analysis"

            plan.append({
                "step": step,
                "agent": "analysis",
                "action": action,
                "description": f"Analyze research findings for: {query}",
                "depends_on": depends_on
            })
            step += 1

        # Memory storage step
        plan.append({
            "step": step,
            "agent": "memory",
            "action": "store_findings",
            "description": "Store findings for future reference",
            "depends_on": list(range(1, step))
        })

        return plan

    def _execute_plan(self, plan: List[Dict], user_query: str) -> str:
        """Execute the planned sequence of agent interactions"""
        execution_results = {}
        final_result = ""

        try:
            for step_info in plan:
                step_num = step_info["step"]
                agent_name = step_info["agent"]
                action = step_info["action"]

                self.logger.info(f"Executing step {step_num}: {agent_name} - {action}")

                if agent_name == "research":
                    result = self._execute_research_step(user_query, step_info, execution_results)
                elif agent_name == "analysis":
                    result = self._execute_analysis_step(user_query, step_info, execution_results)
                elif agent_name == "memory":
                    result = self._execute_memory_step(user_query, step_info, execution_results)
                else:
                    result = {"error": f"Unknown agent: {agent_name}"}

                execution_results[step_num] = result

            # Synthesize final response
            final_result = self._synthesize_response(user_query, execution_results, plan)

        except Exception as e:
            self.logger.error(f"Error executing plan: {e}")
            final_result = f"I encountered an error while processing your query: {str(e)}"

        return final_result

    def _execute_research_step(self, query: str, step_info: Dict, execution_results: Dict) -> Dict:
        """Execute a research step"""
        try:
            research_message = AgentMessage(
                id=str(uuid.uuid4()),
                sender="Coordinator",
                recipient="ResearchAgent",
                message_type="research_query",
                content={"query": query},
                timestamp=datetime.now()
            )

            response = self.research_agent.process(research_message)
            return response.content

        except Exception as e:
            return {"error": str(e)}

    def _execute_analysis_step(self, query: str, step_info: Dict, execution_results: Dict) -> Dict:
        """Execute an analysis step"""
        try:
            # Get data from previous steps
            research_data = []
            for step_num, result in execution_results.items():
                if isinstance(result, dict) and "findings" in result:
                    research_data.extend(result["findings"])

            action = step_info["action"]

            if action == "compare_approaches":
                message_type = "compare_items"
                content = {"items": research_data, "criteria": ["effectiveness", "complexity", "applicability"]}
            elif action == "analyze_effectiveness":
                message_type = "analyze_data"
                content = {"data": research_data, "type": "effectiveness"}
            elif action == "summarize_findings":
                message_type = "summarize"
                content = {"content": research_data, "max_points": 5}
            else:
                message_type = "analyze_data"
                content = {"data": research_data, "type": "general"}

            analysis_message = AgentMessage(
                id=str(uuid.uuid4()),
                sender="Coordinator",
                recipient="AnalysisAgent",
                message_type=message_type,
                content=content,
                timestamp=datetime.now()
            )

            response = self.analysis_agent.process(analysis_message)
            return response.content

        except Exception as e:
            return {"error": str(e)}

    def _execute_memory_step(self, query: str, step_info: Dict, execution_results: Dict) -> Dict:
        """Execute a memory step"""
        try:
            action = step_info["action"]

            if action == "retrieve_context":
                # Already handled in _get_memory_context
                return {"status": "context_retrieved"}
            elif action == "store_findings":
                # Collect findings from all previous steps
                findings = []
                confidence_scores = []

                for step_num, result in execution_results.items():
                    if isinstance(result, dict):
                        if "findings" in result:
                            for finding in result["findings"]:
                                findings.append({
                                    "content": finding.get("content", str(finding)),
                                    "topic": finding.get("topic", "general"),
                                    "source_agent": "ResearchAgent",
                                    "confidence": finding.get("relevance", 0.8)
                                })
                        elif "insights" in result:
                            for insight in result["insights"]:
                                findings.append({
                                    "content": insight,
                                    "topic": "analysis",
                                    "source_agent": "AnalysisAgent",
                                    "confidence": 0.8
                                })

                # Store each finding
                for finding in findings:
                    store_message = AgentMessage(
                        id=str(uuid.uuid4()),
                        sender="Coordinator",
                        recipient="MemoryAgent",
                        message_type="store_knowledge",
                        content=finding,
                        timestamp=datetime.now()
                    )
                    self.memory_agent.process(store_message)

                return {"status": "findings_stored", "count": len(findings)}

        except Exception as e:
            return {"error": str(e)}

    def _synthesize_response(self, query: str, execution_results: Dict, plan: List[Dict]) -> str:
        """Synthesize the final response from all execution results"""
        try:
            response_parts = []

            # Add research findings
            for step_num, result in execution_results.items():
                if isinstance(result, dict) and "findings" in result:
                    findings = result["findings"]
                    if findings:
                        response_parts.append("**Research Findings:**")
                        for i, finding in enumerate(findings[:5], 1):
                            content = finding.get("content", str(finding))
                            response_parts.append(f"{i}. {content}")
                        response_parts.append("")

            # Add analysis insights
            for step_num, result in execution_results.items():
                if isinstance(result, dict) and "insights" in result:
                    insights = result["insights"]
                    if insights:
                        response_parts.append("**Analysis:**")
                        for insight in insights:
                            response_parts.append(f"• {insight}")
                        response_parts.append("")

                # Add comparison results
                if isinstance(result, dict) and "recommendation" in result:
                    rec = result["recommendation"]
                    response_parts.append("**Recommendation:**")
                    response_parts.append(f"• {rec.get('recommended_approach', 'No specific recommendation')}")
                    response_parts.append(f"• Reasoning: {rec.get('reasoning', 'Based on analysis')}")
                    response_parts.append("")

                # Add summary results
                if isinstance(result, dict) and "key_points" in result:
                    key_points = result["key_points"]
                    if key_points:
                        response_parts.append("**Summary:**")
                        for point in key_points:
                            response_parts.append(f"• {point}")
                        response_parts.append("")

            # Handle memory retrieval
            if any("retrieve_context" in str(step) for step in plan):
                response_parts.insert(0, "Based on our previous discussions:")
                response_parts.insert(1, "")

            # If no specific results, provide a general response
            if not response_parts:
                response_parts = [
                    "I've processed your query and searched through available information.",
                    "While I may not have found highly specific details, I can help you explore this topic further.",
                    "Please feel free to ask more specific questions about particular aspects you're interested in."
                ]

            return "\n".join(response_parts)

        except Exception as e:
            self.logger.error(f"Error synthesizing response: {e}")
            return f"I've processed your query but encountered an issue synthesizing the response: {str(e)}"

    def _store_conversation(self, user_query: str, response: str):
        """Store the conversation in memory"""
        try:
            store_message = AgentMessage(
                id=str(uuid.uuid4()),
                sender="Coordinator",
                recipient="MemoryAgent",
                message_type="store_conversation",
                content={
                    "user_query": user_query,
                    "response": response,
                    "metadata": {
                        "timestamp": datetime.now().isoformat(),
                        "session_id": "current_session"
                    }
                },
                timestamp=datetime.now()
            )

            self.memory_agent.process(store_message)
        except Exception as e:
            self.logger.error(f"Error storing conversation: {e}")


class MultiAgentChatSystem:
    """Main system class that provides the interface for the multi-agent chat system"""

    def __init__(self):
        self.coordinator = Coordinator()
        self.logger = logging.getLogger("MultiAgentSystem")
        self.session_id = str(uuid.uuid4())

    def process_query(self, user_input: str) -> Dict[str, Any]:
        """Process a user query and return the response"""
        self.logger.info(f"Session {self.session_id}: Processing query: {user_input}")

        start_time = datetime.now()
        result = self.coordinator.process_user_query(user_input)
        end_time = datetime.now()

        # Add timing information
        result["processing_time"] = (end_time - start_time).total_seconds()
        result["session_id"] = self.session_id

        return result

    def interactive_session(self):
        """Run an interactive session with the user"""
        print("=" * 60)
        print("Multi-Agent Chat System")
        print("=" * 60)
        print("Ask me questions about machine learning, neural networks, optimization, etc.")
        print("Type 'quit' or 'exit' to end the session.")
        print("=" * 60)

        while True:
            try:
                user_input = input("\nYou: ").strip()

                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("\nGoodbye! Thank you for using the Multi-Agent Chat System.")
                    break

                if not user_input:
                    print("Please enter a question or type 'quit' to exit.")
                    continue

                print("\nProcessing your query...")
                result = self.process_query(user_input)

                print(f"\nBot: {result.get('result', 'No response generated')}")

                # Show additional information if requested
                if result.get("execution_plan"):
                    print(
                        f"\n[Execution involved {len(result['execution_plan'])} steps with agents: {', '.join(set(step['agent'] for step in result['execution_plan']))}]")

                if result.get("processing_time"):
                    print(f"[Processing time: {result['processing_time']:.2f} seconds]")

            except KeyboardInterrupt:
                print("\n\nSession interrupted. Goodbye!")
                break
            except Exception as e:
                print(f"\nError: {e}")
                print("Please try asking your question in a different way.")


# Test scenarios implementation
class TestScenarios:
    """Test scenarios for the multi-agent system"""

    def __init__(self):
        self.system = MultiAgentChatSystem()
        self.test_results = {}

    def run_all_tests(self):
        """Run all test scenarios"""
        print("Running all test scenarios...")
        print("=" * 60)

        scenarios = [
            ("simple_query", "What are the main types of neural networks?"),
            ("complex_query",
             "Research transformer architectures, analyze their computational efficiency, and summarize key trade-offs."),
            ("memory_test", "What did we discuss about neural networks earlier?"),
            ("multi_step",
             "Find recent papers on reinforcement learning, analyze their methodologies, and identify common challenges."),
            ("collaborative", "Compare two machine-learning approaches and recommend which is better for our use case.")
        ]

        for test_name, query in scenarios:
            print(f"\n{'=' * 20} {test_name.upper()} {'=' * 20}")
            print(f"Query: {query}")
            print("-" * 60)

            try:
                result = self.system.process_query(query)
                self.test_results[test_name] = result

                print(f"Response: {result.get('result', 'No response')}")
                print(f"Processing time: {result.get('processing_time', 0):.2f}s")
                print(f"Agents used: {', '.join(set(step['agent'] for step in result.get('execution_plan', [])))}")

                # Save output to file
                self._save_test_output(test_name, query, result)

            except Exception as e:
                print(f"Error in {test_name}: {e}")
                self.test_results[test_name] = {"error": str(e)}

    def _save_test_output(self, test_name: str, query: str, result: Dict):
        """Save test output to file"""
        try:
            # Create outputs directory if it doesn't exist
            outputs_dir = Path("outputs")
            outputs_dir.mkdir(exist_ok=True)

            # Create output content
            output_content = [
                f"Test Scenario: {test_name}",
                f"Query: {query}",
                f"Timestamp: {datetime.now().isoformat()}",
                "=" * 60,
                "",
                "RESPONSE:",
                result.get('result', 'No response generated'),
                "",
                "EXECUTION DETAILS:",
                f"Processing Time: {result.get('processing_time', 0):.2f} seconds",
                f"Query Complexity: {result.get('query_analysis', {}).get('complexity', 'unknown')}",
                f"Agents Used: {', '.join(set(step['agent'] for step in result.get('execution_plan', [])))}",
                "",
                "EXECUTION PLAN:"
            ]

            for step in result.get('execution_plan', []):
                output_content.append(f"Step {step['step']}: {step['agent']} - {step['description']}")

            if result.get('memory_used'):
                output_content.extend(["", "Memory was used to inform this response."])

            # Write to file
            output_file = outputs_dir / f"{test_name}.txt"
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write('\n'.join(output_content))

            print(f"Output saved to: {output_file}")

        except Exception as e:
            print(f"Error saving output: {e}")


def main():
    """Main entry point"""
    if len(sys.argv) > 1:
        if sys.argv[1] == "test":
            # Run test scenarios
            tester = TestScenarios()
            tester.run_all_tests()
        elif sys.argv[1] == "interactive":
            # Run interactive session
            system = MultiAgentChatSystem()
            system.interactive_session()
        else:
            print("Usage: python multiagent_system.py [test|interactive]")
    else:
        # Default to interactive mode
        system = MultiAgentChatSystem()
        system.interactive_session()


if __name__ == "__main__":
    main()