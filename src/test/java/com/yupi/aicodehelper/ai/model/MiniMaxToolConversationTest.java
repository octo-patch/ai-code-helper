package com.yupi.aicodehelper.ai.model;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.sun.net.httpserver.HttpServer;
import dev.langchain4j.agent.tool.Tool;
import dev.langchain4j.model.chat.listener.ChatModelListener;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.service.TokenStream;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.mockito.Mockito.mock;

class MiniMaxToolConversationTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    interface Tutor {
        String chat(String question);
        TokenStream stream(String question);
    }

    static class StudyTopics {
        @Tool("Look up a study topic")
        String topic() {
            return "Java";
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void preservesThinkingAlongsideTheToolCall(boolean streaming) throws Exception {
        List<JsonNode> requests = new CopyOnWriteArrayList<>();
        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/v1/chat/completions", exchange -> {
            try (exchange) {
                requests.add(JSON.readTree(exchange.getRequestBody()));
                boolean first = requests.size() == 1;
                String completion = completion(first, streaming);
                exchange.getResponseHeaders().set("Content-Type",
                        streaming ? "text/event-stream" : "application/json");
                byte[] bytes = completion.getBytes(StandardCharsets.UTF_8);
                exchange.sendResponseHeaders(200, bytes.length);
                exchange.getResponseBody().write(bytes);
            }
        });
        server.start();
        try {
            MiniMaxChatModelConfig config = new MiniMaxChatModelConfig();
            config.setApiKey("test-key");
            config.setBaseUrl("http://127.0.0.1:" + server.getAddress().getPort() + "/v1");
            config.setModelName("MiniMax-M4");
            config.setChatModelListener(mock(ChatModelListener.class));
            Tutor tutor = AiServices.builder(Tutor.class)
                    .chatModel(config.miniMaxChatModel())
                    .streamingChatModel(config.miniMaxStreamingChatModel())
                    .tools(new StudyTopics())
                    .build();
            String question = "Find me a study topic";
            if (streaming) {
                CompletableFuture<String> answer = new CompletableFuture<>();
                tutor.stream(question)
                        .onPartialResponse(ignored -> {})
                        .onCompleteResponse(response -> answer.complete(response.aiMessage().text()))
                        .onError(answer::completeExceptionally)
                        .start();
                assertEquals("Study Java.", answer.get(10, TimeUnit.SECONDS));
            } else {
                assertEquals("Study Java.", tutor.chat(question));
            }
            assertEquals(2, requests.size());
            JsonNode followUp = requests.get(1);
            assertEquals("MiniMax-M4", followUp.path("model").asText());
            assertEquals("Check the topic.", followUp.at("/messages/1/reasoning_content").asText());
            assertEquals("tool-1", followUp.at("/messages/1/tool_calls/0/id").asText());
            assertEquals("tool-1", followUp.at("/messages/2/tool_call_id").asText());
            assertEquals("Java", followUp.at("/messages/2/content").asText());
        } finally {
            server.stop(0);
        }
    }

    private static String completion(boolean toolCall, boolean streaming) {
        String message = toolCall ? """
                {"role":"assistant","reasoning_content":"Check the topic.","tool_calls":[{
                  "index":0,"id":"tool-1","type":"function","function":{"name":"topic","arguments":"{}"}}]}
                """ : """
                {"role":"assistant","content":"Study Java."}
                """;
        String body = """
                {"id":"completion","model":"MiniMax-M4","choices":[{"index":0,"%s":%s,"finish_reason":"%s"}]}
                """.formatted(streaming ? "delta" : "message", message.strip(), toolCall ? "tool_calls" : "stop");
        return streaming ? "data: " + body.replace("\n", "") + "\n\ndata: [DONE]\n\n" : body;
    }
}
