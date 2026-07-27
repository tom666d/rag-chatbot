class Chatbot:
    def __init__(self, qa_chain):
        self.qa_chain = qa_chain
        self.conversation_history = []

    def get_response(self, query):
        try:
            # New LCEL chain returns string directly (not a dict)
            answer = self.qa_chain.invoke(query)

            self.conversation_history.append({
                "query": query,
                "answer": answer
            })

            return answer

        except Exception as e:
            return f"An error occurred: {str(e)}"

    def clear_history(self):
        self.conversation_history = []

    def get_history(self):
        return self.conversation_history