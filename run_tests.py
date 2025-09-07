#!/usr/bin/env python3
"""
Test runner script for the Multi-Agent Chat System
This script can be used to quickly verify the system is working correctly
"""

import sys
import os
from pathlib import Path

# Add the current directory to path so we can import our modules
sys.path.insert(0, str(Path(__file__).parent))

from multiagent_system import MultiAgentChatSystem, TestScenarios


def quick_test():
    """Run a quick functionality test"""
    print("Quick Functionality Test")
    print("=" * 40)

    system = MultiAgentChatSystem()

    test_queries = [
        "What are neural networks?",
        "Compare neural networks and traditional algorithms",
        "What did we discuss earlier?"
    ]

    for i, query in enumerate(test_queries, 1):
        print(f"\nTest {i}: {query}")
        print("-" * 40)

        try:
            result = system.process_query(query)
            response = result.get('result', 'No response')

            # Truncate long responses for readability
            if len(response) > 200:
                response = response[:200] + "..."

            print(f"Response: {response}")
            print(f"Time: {result.get('processing_time', 0):.2f}s")

            if result.get('execution_plan'):
                agents_used = set(step['agent'] for step in result['execution_plan'])
                print(f"Agents: {', '.join(agents_used)}")

        except Exception as e:
            print(f"ERROR: {e}")


def full_test():
    """Run the full test suite"""
    print("Running Full Test Suite")
    print("=" * 40)

    tester = TestScenarios()
    tester.run_all_tests()


def interactive_test():
    """Run interactive session for manual testing"""
    print("Starting Interactive Test Session")
    print("=" * 40)

    system = MultiAgentChatSystem()
    system.interactive_session()


def main():
    if len(sys.argv) > 1:
        mode = sys.argv[1].lower()

        if mode == "quick":
            quick_test()
        elif mode == "full":
            full_test()
        elif mode == "interactive":
            interactive_test()
        else:
            print("Usage: python run_tests.py [quick|full|interactive]")
    else:
        # Default to quick test
        quick_test()


if __name__ == "__main__":
    main()