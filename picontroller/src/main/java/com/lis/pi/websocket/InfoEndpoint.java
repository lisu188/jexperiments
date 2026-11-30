package com.lis.pi.websocket;

import com.lis.pi.monitor.Monitor;

import jakarta.websocket.CloseReason;
import jakarta.websocket.Endpoint;
import jakarta.websocket.EndpointConfig;
import jakarta.websocket.Session;
import java.util.Collections;
import java.util.HashSet;
import java.util.Set;

public class InfoEndpoint extends Endpoint {
    private static Set<Session> sessions = Collections
            .synchronizedSet(new HashSet<Session>());

    public static synchronized void broadcast(String message) {
        for (Session session : sessions) {
            session.getAsyncRemote().sendText(message);
        }
    }

    @Override
    public void onClose(Session session, CloseReason closeReason) {
        sessions.remove(session);
    }

    @Override
    public void onOpen(final Session session, EndpointConfig config) {
        for (Monitor monitor : Monitor.getMonitors()) {
            session.getAsyncRemote().sendText(monitor.getValueString());
        }
        sessions.add(session);
    }
}
