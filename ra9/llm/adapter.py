"""
LLM Adapter for Ollama Integration

Provides streaming and non-streaming LLM generation, embeddings, and model information.
Handles retries, timeouts, and deterministic generation.
"""

import asyncio
import atexit
import json
import time
import hashlib
from typing import AsyncGenerator, Dict, List, Optional, Any
import aiohttp
from aiohttp import ClientTimeout, ClientError
import requests
import threading

from ra9.config import get_config


class LLMAdapter:
    """Unified adapter for LLM operations with streaming support (Ollama + Gemini)"""
    
    def __init__(self, config=None):
        self.config = config or get_config()
        self.session: Optional[aiohttp.ClientSession] = None
        self._model_cache: Dict[str, Dict[str, Any]] = {}
    
    async def __aenter__(self):
        """Async context manager entry"""
        await self._ensure_session()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        await self.close()
    
    async def _ensure_session(self):
        """Ensure HTTP session is created"""
        if self.session is None or self.session.closed:
            timeout = ClientTimeout(total=self.config.timeout_ms / 1000)
            self.session = aiohttp.ClientSession(timeout=timeout)
    
    async def close(self):
        """Close HTTP session"""
        try:
            if self.session and not self.session.closed:
                await self.session.close()
        except Exception:
            pass
    
    async def generate_stream(
        self,
        prompt: str,
        model: str,
        params: Optional[Dict[str, Any]] = None,
        seed: Optional[int] = None
    ) -> AsyncGenerator[str, None]:
        """
        Stream tokens from Ollama with retry logic
        
        Args:
            prompt: Input prompt text
            model: Model name to use
            params: Additional parameters (temperature, top_p, etc.)
            seed: Random seed for deterministic generation
            
        Yields:
            str: Individual tokens as they are generated
        """
        await self._ensure_session()
        
        # Prepare request payload
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": True,
            "options": {}
        }
        
        # Add parameters
        if params:
            payload["options"].update(params)
        
        # Set deterministic mode
        if self.config.deterministic_mode or seed is not None:
            payload["options"]["temperature"] = 0.0
            if seed is not None:
                payload["options"]["seed"] = seed
        
        # Choose provider and route accordingly
        if self.config.llm_provider == "gemini":
            print(f"DEBUG: Starting Gemini streaming for model: {model}")
            async for token in self._generate_stream_gemini(prompt, model, params, seed):
                print(f"DEBUG: Received token: {token}")
                yield token
            return
        
        # Default to Ollama
        # Retry logic with exponential backoff
        for attempt in range(self.config.max_retries):
            try:
                async with self.session.post(
                    f"{self.config.ollama_host}/api/generate",
                    json=payload,
                    headers=self._get_headers()
                ) as response:
                    response.raise_for_status()
                    
                    async for line in response.content:
                        if line:
                            try:
                                data = json.loads(line.decode('utf-8'))
                                if "response" in data:
                                    yield data["response"]
                                if data.get("done", False):
                                    break
                            except json.JSONDecodeError:
                                continue
                    return
                    
            except (ClientError, asyncio.TimeoutError) as e:
                if attempt == self.config.max_retries - 1:
                    raise RuntimeError(f"LLM request failed after {self.config.max_retries} attempts: {e}")
                
                # Exponential backoff
                wait_time = 2 ** attempt
                await asyncio.sleep(wait_time)
    
    async def generate(
        self,
        prompt: str,
        model: str,
        params: Optional[Dict[str, Any]] = None,
        seed: Optional[int] = None
    ) -> str:
        """
        Non-streaming generation (consumes stream)
        
        Args:
            prompt: Input prompt text
            model: Model name to use
            params: Additional parameters
            seed: Random seed for deterministic generation
            
        Returns:
            str: Complete generated text
        """
        response = ""
        async for token in self.generate_stream(prompt, model, params, seed):
            response += token
        return response
    
    async def embed(self, text: str, model: str) -> List[float]:
        """
        Generate embeddings for text
        
        Args:
            text: Text to embed
            model: Embedding model name
            
        Returns:
            List[float]: Embedding vector
        """
        await self._ensure_session()
        
        payload = {
            "model": model,
            "prompt": text
        }
        
        for attempt in range(self.config.max_retries):
            try:
                async with self.session.post(
                    f"{self.config.ollama_host}/api/embeddings",
                    json=payload,
                    headers=self._get_headers()
                ) as response:
                    response.raise_for_status()
                    data = await response.json()
                    return data.get("embedding", [])
                    
            except (ClientError, asyncio.TimeoutError) as e:
                if attempt == self.config.max_retries - 1:
                    raise RuntimeError(f"Embedding request failed after {self.config.max_retries} attempts: {e}")
                
                wait_time = 2 ** attempt
                await asyncio.sleep(wait_time)
    
    async def model_info(self, model: str) -> Dict[str, Any]:
        """
        Get model information and version hash
        
        Args:
            model: Model name
            
        Returns:
            Dict containing model metadata and version hash
        """
        if model in self._model_cache:
            return self._model_cache[model]
        
        await self._ensure_session()
        
        try:
            async with self.session.post(
                f"{self.config.ollama_host}/api/show",
                json={"name": model},
                headers=self._get_headers()
            ) as response:
                response.raise_for_status()
                data = await response.json()
                
                # Create version hash from model details
                model_hash = hashlib.sha256(
                    json.dumps(data, sort_keys=True).encode()
                ).hexdigest()[:16]
                
                info = {
                    "name": model,
                    "version": model_hash,
                    "size": data.get("size", 0),
                    "modified_at": data.get("modified_at", ""),
                    "details": data
                }
                
                self._model_cache[model] = info
                return info
                
        except (ClientError, asyncio.TimeoutError) as e:
            # Return basic info if model details unavailable
            return {
                "name": model,
                "version": "unknown",
                "size": 0,
                "modified_at": "",
                "details": {}
            }
    
    def _get_headers(self) -> Dict[str, str]:
        """Get HTTP headers for requests"""
        headers = {"Content-Type": "application/json"}
        
        # Add ngrok bypass header for ngrok URLs
        if "ngrok" in self.config.ollama_host:
            headers["ngrok-skip-browser-warning"] = "true"
        
        if self.config.ollama_api_key:
            headers["Authorization"] = f"Bearer {self.config.ollama_api_key}"
        
        return headers
    
    def _is_ngrok_url(self) -> bool:
        """Check if the Ollama host is a ngrok URL"""
        return "ngrok" in self.config.ollama_host
    
    async def _generate_stream_gemini(self, prompt: str, model: Optional[str] = None, params: Optional[Dict[str, Any]] = None, seed: Optional[int] = None) -> AsyncGenerator[str, None]:
        """Generate streaming text using Gemini API"""
        if not self.config.gemini_api_key:
            raise ValueError("Gemini API key not configured")
        
        model_name = model or self.config.gemini_model
        
        # Prepare request payload
        payload = {
            "contents": [{
                "parts": [{"text": prompt}]
            }],
            "generationConfig": {
                "temperature": 0.7,
                "topK": 40,
                "topP": 0.95,
                "maxOutputTokens": 2048,
            }
        }
        
        # Set deterministic mode
        if self.config.deterministic_mode or seed is not None:
            payload["generationConfig"]["temperature"] = 0.0
            if seed is not None:
                payload["generationConfig"]["seed"] = seed
        
        # Retry logic with exponential backoff
        for attempt in range(self.config.max_retries):
            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:streamGenerateContent"
                headers = {
                    "Content-Type": "application/json",
                    "x-goog-api-key": self.config.gemini_api_key
                }
                
                async with self.session.post(url, json=payload, headers=headers) as response:
                    response.raise_for_status()
                    
                    # Gemini streaming: Read as text stream and parse JSON chunks
                    # Gemini returns chunks that may be complete JSON objects or partial
                    # Format can be: "data: {...}\n" (SSE) or raw JSON lines
                    buffer = ""
                    async for chunk in response.content.iter_chunked(8192):
                        if chunk:
                            buffer += chunk.decode('utf-8', errors='replace')
                            
                            # Try to extract complete JSON objects from buffer
                            # Process complete JSON objects (handles both SSE and raw JSON)
                            while True:
                                # Try SSE format first: "data: {...}\n"
                                if buffer.startswith('data: '):
                                    # Find end of line
                                    if '\n' not in buffer:
                                        break
                                    line, buffer = buffer.split('\n', 1)
                                    data_str = line[6:].strip()  # Remove 'data: ' prefix
                                    if data_str == '[DONE]' or data_str == 'null':
                                        continue
                                    
                                    # Try to parse as JSON
                                    try:
                                        parsed = json.loads(data_str)
                                        for text_chunk in self._extract_text_from_parsed(parsed):
                                            yield text_chunk
                                    except json.JSONDecodeError:
                                        continue
                                
                                # Try raw JSON object format (starts with { or [)
                                elif buffer.strip().startswith('{') or buffer.strip().startswith('['):
                                    # Try to find complete JSON object/array
                                    try:
                                        # Find matching braces/brackets
                                        brace_count = 0
                                        bracket_count = 0
                                        json_end = -1
                                        in_string = False
                                        escape = False
                                        
                                        for i, char in enumerate(buffer):
                                            if escape:
                                                escape = False
                                                continue
                                            if char == '\\':
                                                escape = True
                                                continue
                                            if char == '"':
                                                in_string = not in_string
                                                continue
                                            if in_string:
                                                continue
                                            
                                            if char == '{':
                                                brace_count += 1
                                            elif char == '}':
                                                brace_count -= 1
                                            elif char == '[':
                                                bracket_count += 1
                                            elif char == ']':
                                                bracket_count -= 1
                                            
                                            if brace_count == 0 and bracket_count == 0 and i > 0:
                                                json_end = i + 1
                                                break
                                        
                                        if json_end > 0:
                                            json_str = buffer[:json_end].strip()
                                            buffer = buffer[json_end:].lstrip('\n,')
                                            
                                            parsed = json.loads(json_str)
                                            for text_chunk in self._extract_text_from_parsed(parsed):
                                                yield text_chunk
                                        else:
                                            # Incomplete JSON, wait for more data
                                            break
                                    except (json.JSONDecodeError, ValueError):
                                        # If we can't parse, skip a character and try again
                                        if len(buffer) > 1:
                                            buffer = buffer[1:]
                                        else:
                                            break
                                else:
                                    # No valid JSON start, skip a character
                                    if len(buffer) > 0:
                                        buffer = buffer[1:]
                                    else:
                                        break
                    
                    # Process any remaining complete JSON in buffer
                    if buffer.strip():
                        try:
                            # Try to parse remaining buffer as complete JSON
                            parsed = json.loads(buffer.strip())
                            for text_chunk in self._extract_text_from_parsed(parsed):
                                yield text_chunk
                        except:
                            pass
                    
            except (ClientError, asyncio.TimeoutError) as e:
                if attempt == self.config.max_retries - 1:
                    raise RuntimeError(f"Gemini request failed after {self.config.max_retries} attempts: {e}")
                
                # Exponential backoff
                await asyncio.sleep(2 ** attempt)
    
    def _extract_text_from_parsed(self, parsed: Any) -> List[str]:
        """Extract text chunks from parsed Gemini response"""
        text_chunks = []
        
        # Handle array format: [{...}, {...}]
        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict) and "candidates" in item:
                    for candidate in item["candidates"]:
                        if "content" in candidate and "parts" in candidate["content"]:
                            for part in candidate["content"]["parts"]:
                                if "text" in part:
                                    text = part["text"]
                                    if text:
                                        text_chunks.append(text)
        
        # Handle single object format: {...}
        elif isinstance(parsed, dict):
            if "candidates" in parsed:
                for candidate in parsed["candidates"]:
                    if "content" in candidate and "parts" in candidate["content"]:
                        for part in candidate["content"]["parts"]:
                            if "text" in part:
                                text = part["text"]
                                if text:
                                    text_chunks.append(text)
        
        return text_chunks
    
    async def health_check(self) -> bool:
        """
        Check if LLM service is available
        
        Returns:
            bool: True if service is healthy
        """
        try:
            await self._ensure_session()
            
            if self.config.llm_provider == "gemini":
                # Test Gemini API
                if not self.config.gemini_api_key:
                    return False
                    
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.config.gemini_model}"
                headers = {"x-goog-api-key": self.config.gemini_api_key}
                
                async with self.session.get(url, headers=headers) as response:
                    return response.status == 200
            else:
                # Test Ollama API
                async with self.session.get(
                    f"{self.config.ollama_host}/api/tags",
                    headers=self._get_headers()
                ) as response:
                    return response.status == 200
        except:
            return False


def create_llm_adapter(config=None) -> LLMAdapter:
    """Factory function to create LLM adapter"""
    adapter = LLMAdapter(config)
    # Register exit hook once per adapter instance
    def _cleanup():
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                loop.create_task(adapter.close())
            else:
                loop.run_until_complete(adapter.close())
        except Exception:
            pass
    atexit.register(_cleanup)
    return adapter
