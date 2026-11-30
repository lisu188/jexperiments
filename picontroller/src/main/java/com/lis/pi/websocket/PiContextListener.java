package com.lis.pi.websocket;

import org.apache.logging.log4j.LogManager;
import org.apache.tomcat.websocket.server.WsContextListener;

import jakarta.servlet.ServletContext;
import jakarta.servlet.ServletContextEvent;
import jakarta.websocket.DeploymentException;
import jakarta.websocket.server.ServerContainer;

public class PiContextListener extends WsContextListener {
    private final ServletContext context;

    public PiContextListener(ServletContext context) {
        super();
        this.context = context;
    }

    @Override
    public void contextDestroyed(ServletContextEvent sce) {
        ServletContextEvent event = new ServletContextEvent(context);
        super.contextDestroyed(event);

    }

    @Override
    public void contextInitialized(ServletContextEvent sce) {
        try {
            ServletContextEvent event = new ServletContextEvent(context);
            super.contextInitialized(event);
            final ServerContainer serverContainer = (ServerContainer) sce
                    .getServletContext().getAttribute(
                            "jakarta.websocket.server.ServerContainer");
            serverContainer.addEndpoint(new InfoEndpointConfig());
        } catch (DeploymentException e) {
            LogManager.getLogger(getClass()).error("Error", e);
        }

    }
}
