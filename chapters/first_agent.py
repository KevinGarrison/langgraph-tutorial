from langgraph.graph import MessagesState, StateGraph, START, END
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from typing import Optional

load_dotenv()

class State(MessagesState):
    docs: Optional[list[str]]

graph_builder = StateGraph(state_schema=State)
llm = init_chat_model(model="openai:gpt-4.1")

def node_1(state: State):
    return {"messages": [llm.invoke(state["messages"])]}

def node_2(state: State):
    prev_texts = [m.content for m in state["messages"]]
    return {"messages": [llm.invoke("Tell me a joke")], "docs": prev_texts}

graph_builder.add_node("node_1", node_1)
graph_builder.add_node("node_2", node_2)
graph_builder.add_edge(START, "node_1")
graph_builder.add_edge("node_1", "node_2")
graph_builder.add_edge("node_2", END)

graph = graph_builder.compile()

def stream_graph_updates(user_input: str):
    for event in graph.stream({"messages": [{"role": "user", "content": user_input}]}):
        print(event)
               

def main():
    while True:
        try:
            user_input = input("User: ")
            if user_input.lower() in ["quit", "exit", "q"]:
                print("Goodbye!")
                break
            stream_graph_updates(user_input)
        except:
            user_input = "What do you know about LangGraph?"
            print("User: " + user_input)
            stream_graph_updates(user_input)
            break

if __name__ == "__main__":
    main()