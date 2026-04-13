package com.example;

import java.io.IOException;
import java.io.BufferedReader;
import java.io.InputStreamReader;

/**
 * Main class for the test-jar project.
 */
public class Main {
    public static void main(String[] args) {
        System.out.println("Hello, World!");

        // Call the Python script
        try {
            String pythonExe = "C:\\Users\\Rayen\\Desktop\\Sopra\\test_jar\\.venv\\Scripts\\python.exe";
            ProcessBuilder pb = new ProcessBuilder(pythonExe, "hello.py");
            pb.directory(new java.io.File("C:\\Users\\Rayen\\Desktop\\Sopra\\test_jar"));
            
            // Redirect error stream to output
            pb.redirectErrorStream(true);
            
            Process p = pb.start();
            System.out.println("Python script launched.");
            
            // Read and print output (for debugging)
            BufferedReader reader = new BufferedReader(
                new InputStreamReader(p.getInputStream())
            );
            String line;
            while ((line = reader.readLine()) != null) {
                System.out.println("[Python] " + line);
            }
            
            p.waitFor();
            
        } catch (IOException | InterruptedException e) {
            e.printStackTrace();
        }
    }
}