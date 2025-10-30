import weaviate
from weaviate.classes.config import Configure, Property, DataType
from weaviate.classes.query import MetadataQuery
from datetime import datetime
import sys
import os
import time
from openai import OpenAI

class OpenAIWeaviateChat:
    def __init__(self, api_key=None, weaviate_url="http://localhost:8080", model="gpt-3.5-turbo"):
        """
        Initialize the chat system with OpenAI API and Weaviate
        
        Args:
            api_key: OpenAI API key (or set OPENAI_API_KEY env variable)
            weaviate_url: Weaviate instance URL
            model: OpenAI model to use (gpt-3.5-turbo, gpt-4, etc.)
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key required. Set OPENAI_API_KEY env variable or pass api_key parameter.")
        
        self.client = OpenAI(api_key=self.api_key)
        self.model = model
        self.weaviate_client = weaviate.connect_to_local(host="localhost", port=8080)
        self.collection_name = "ChatHistory"
        
        # Rate limiting settings
        self.last_request_time = 0
        self.min_request_interval = 1.0  # Minimum 1 second between requests
        self.request_count = 0
        self.request_window_start = time.time()
        self.max_requests_per_minute = 20  # Conservative limit
        
        self.setup_collection()
        
    def setup_collection(self):
        """Create Weaviate collection for chat history if it doesn't exist"""
        try:
            if self.weaviate_client.collections.exists(self.collection_name):
                self.collection = self.weaviate_client.collections.get(self.collection_name)
                print(f"Connected to existing collection: {self.collection_name}")
            else:
                self.collection = self.weaviate_client.collections.create(
                    name=self.collection_name,
                    vectorizer_config=Configure.Vectorizer.text2vec_transformers(),
                    properties=[
                        Property(name="role", data_type=DataType.TEXT),
                        Property(name="content", data_type=DataType.TEXT),
                        Property(name="timestamp", data_type=DataType.DATE),
                    ]
                )
                print(f"Created new collection: {self.collection_name}")
        except Exception as e:
            print(f"Error setting up collection: {e}")
            raise
    
    def rate_limit_check(self):
        """
        Check and enforce rate limits to avoid hitting OpenAI API limits
        """
        current_time = time.time()
        
        # Reset counter if minute has passed
        if current_time - self.request_window_start > 60:
            self.request_count = 0
            self.request_window_start = current_time
        
        # Check if we've hit the per-minute limit
        if self.request_count >= self.max_requests_per_minute:
            sleep_time = 60 - (current_time - self.request_window_start)
            if sleep_time > 0:
                print(f"Rate limit reached. Waiting {sleep_time:.1f} seconds...")
                time.sleep(sleep_time)
                self.request_count = 0
                self.request_window_start = time.time()
        
        # Ensure minimum interval between requests
        time_since_last = current_time - self.last_request_time
        if time_since_last < self.min_request_interval:
            sleep_time = self.min_request_interval - time_since_last
            time.sleep(sleep_time)
        
        self.last_request_time = time.time()
        self.request_count += 1
    
    def store_message(self, role, content):
        """
        Store a message in Weaviate
        
        Args:
            role: 'user' or 'assistant'
            content: The message content
        """
        try:
            timestamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
            
            self.collection.data.insert(
                properties={
                    "role": role,
                    "content": content,
                    "timestamp": timestamp
                }
            )
            print(f"✓ Stored {role} message in Weaviate")
        except Exception as e:
            print(f"Error storing message: {e}")
    
    def retrieve_context(self, query, limit=5):
        """
        Retrieve relevant context from Weaviate based on query
        
        Args:
            query: The user's current query
            limit: Maximum number of relevant messages to retrieve
            
        Returns:
            List of relevant messages
        """
        try:
            response = self.collection.query.near_text(
                query=query,
                limit=limit,
                return_metadata=MetadataQuery(distance=True)
            )
            
            context_messages = []
            for obj in response.objects:
                context_messages.append({
                    "role": obj.properties["role"],
                    "content": obj.properties["content"],
                    "distance": obj.metadata.distance
                })
            
            return context_messages
        except Exception as e:
            print(f"Error retrieving context: {e}")
            return []
    
    def build_messages(self, user_input, context_messages):
        """
        Build the messages array for OpenAI API with retrieved context
        
        Args:
            user_input: Current user query
            context_messages: Retrieved relevant messages
            
        Returns:
            List of message dicts for OpenAI API
        """
        messages = [
            {
                "role": "system",
                "content": "You are a helpful AI assistant. Use the conversation history provided to give contextually relevant responses."
            }
        ]
        
        # Add relevant context if available
        if context_messages:
            context_str = "Here is relevant conversation history:\n\n"
            for msg in context_messages:
                context_str += f"{msg['role'].upper()}: {msg['content']}\n\n"
            
            messages.append({
                "role": "system",
                "content": context_str
            })
        
        # Add current user message
        messages.append({
            "role": "user",
            "content": user_input
        })
        
        return messages
    
    def call_openai(self, messages):
        """
        Call OpenAI API with rate limiting
        
        Args:
            messages: List of message dicts
            
        Returns:
            Generated response text
        """
        try:
            # Apply rate limiting
            self.rate_limit_check()
            
            print(f"🔄 Calling OpenAI API ({self.model})...")
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.7,
                max_tokens=500,
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            if "rate_limit" in str(e).lower():
                print(f"⚠️  Rate limit hit! Waiting 60 seconds...")
                time.sleep(60)
                return self.call_openai(messages)  # Retry
            else:
                print(f"Error calling OpenAI API: {e}")
                return None
    
    def chat(self, user_input):
        """
        Main chat function - stores input, retrieves context, generates response
        
        Args:
            user_input: User's message
            
        Returns:
            Assistant's response
        """
        # Store user input
        self.store_message("user", user_input)
        
        # Retrieve relevant context
        print("🔍 Retrieving relevant context...")
        context = self.retrieve_context(user_input, limit=5)
        
        if context:
            print(f"✓ Found {len(context)} relevant past messages")
        
        # Build messages for API
        messages = self.build_messages(user_input, context)
        
        # Generate response
        response = self.call_openai(messages)
        
        if response:
            # Store assistant response
            self.store_message("assistant", response)
            return response
        else:
            return "Sorry, I encountered an error generating a response."
    
    def close(self):
        """Close Weaviate connection"""
        self.weaviate_client.close()


def main():
    # Configuration
    API_KEY = os.getenv("OPENAI_API_KEY")
    MODEL = "gpt-3.5-turbo"  # or "gpt-4" for better quality
    
    # Allow overriding via command line
    if len(sys.argv) > 1:
        API_KEY = sys.argv[1]
    
    if len(sys.argv) > 2:
        MODEL = sys.argv[2]
    
    if not API_KEY:
        print("Error: OpenAI API key required!")
        print("Usage: python3 llama.py [API_KEY] [MODEL]")
        print("Or set OPENAI_API_KEY environment variable")
        print("\nExample:")
        print("  export OPENAI_API_KEY='sk-...'")
        print("  python3 llama.py")
        print("\nOr:")
        print("  python3 llama.py sk-... gpt-3.5-turbo")
        sys.exit(1)
    
    print(f"Initializing chat with OpenAI model: {MODEL}")
    print("Connecting to Weaviate...")
    
    try:
        chat_system = OpenAIWeaviateChat(API_KEY, model=MODEL)
        
        print("\n" + "="*60)
        print("Chat system ready! Type 'quit' to exit.")
        print(f"Rate limit: {chat_system.max_requests_per_minute} requests/minute")
        print("="*60 + "\n")
        
        while True:
            user_input = input("\n💬 You: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye! 👋")
                break
            
            if not user_input:
                continue
            
            response = chat_system.chat(user_input)
            print(f"\n🤖 Assistant: {response}")
        
        chat_system.close()
        
    except KeyboardInterrupt:
        print("\n\nChat interrupted. Goodbye! 👋")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
