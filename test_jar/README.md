# Test Jar Project

A native Java project that launches a Python GUI chat application powered by Groq AI.

## Prerequisites

- Java 17+
- Python 3.8+
- Groq API key (get one at https://console.groq.com)

## Setup

1. Install dependencies:
```bash
pip install groq
```

2. Set your Groq API key as an environment variable:
```bash
# Windows
set GROQ_API_KEY=your_api_key_here

# Linux/Mac
export GROQ_API_KEY=your_api_key_here
```

## Building

```bash
mvn clean compile
```

Or manually:
```bash
cd src/main/java
javac com/example/Main.java
```

## Running

```bash
mvn exec:java -Dexec.mainClass="com.example.Main"
```

Or manually:
```bash
cd src/main/java
java com.example.Main
```

This will launch a Python GUI chat interface powered by Groq's AI models.

## Features

- **Chat Interface**: Clean tkinter GUI for conversing with AI
- **Groq AI Integration**: Uses the Groq API with the Mixtral-8x7b-32768 model
- **Message History**: Maintains conversation history for context-aware responses
- **Threading**: Non-blocking UI while waiting for API responses

## Python Chat Script

The `hello.py` script creates a tkinter chat interface that:
- Displays messages from both user and AI
- Sends user messages to Groq API
- Displays AI responses in real-time
- Supports conversational context through message history