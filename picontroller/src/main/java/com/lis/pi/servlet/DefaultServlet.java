package com.lis.pi.servlet;

import com.lis.pi.web.ResourcesManager;

import jakarta.servlet.ServletException;
import jakarta.servlet.http.HttpServlet;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;

public class DefaultServlet extends HttpServlet {
    public long copy(InputStream from, OutputStream to) throws IOException {
        byte[] buf = new byte[1024];
        long total = 0;
        while (true) {
            int r = from.read(buf);
            if (r == -1) {
                break;
            }
            to.write(buf, 0, r);
            total += r;
        }
        return total;
    }

    @Override
    protected void doGet(HttpServletRequest req, HttpServletResponse resp)
            throws ServletException, IOException {
        String path = req.getRequestURI().substring(
                req.getContextPath().length() + 1);

        try (InputStream in = ResourcesManager.getInstance().getWebResourceAsStream(path)) {
            if (in == null) {
                resp.sendError(HttpServletResponse.SC_NOT_FOUND);
                return;
            }
            copy(in, resp.getOutputStream());
        }
    }
}
