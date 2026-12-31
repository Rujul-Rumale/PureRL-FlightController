`timescale 1ns/1ps
module spi_actor_tb;
    parameter INPUTS_N = 44, WIDTH = 16, SHIFT0 = 7, SHIFT1 = 9, SHIFT2 = 7, VECTORS = 1;
    localparam COEFF_BYTES = WIDTH * (INPUTS_N + WIDTH + 5) + 4 * (2 * WIDTH + 5) + 129;
    localparam WAIT_BYTES = (11 * WIDTH * (INPUTS_N + WIDTH + 5) + 12 * (2 * WIDTH + 5) + 31) / 8;
    reg sck = 0, cs_n = 0, mosi = 0;
    wire miso;
    reg [7:0] config_image [0:COEFF_BYTES-1];
    reg [7:0] observations [0:INPUTS_N*VECTORS-1];
    reg [7:0] answers [0:5*VECTORS-1];
    reg [7:0] received;
    integer i, v;
`ifdef BANKED
    shrike_bram_model dut(.sck(sck),.cs_n(cs_n),.mosi(mosi),.miso(miso));
`else
    wire [11:0] ra,wa;
    wire [7:0] wd;
    wire we;
    reg [7:0] mem [0:4095], rd;
    always @(posedge sck) begin
        rd <= mem[ra];
        if (we) mem[wa] <= wd;
    end
    spi_actor #(.INPUTS_N(INPUTS_N), .WIDTH(WIDTH), .SHIFT0(SHIFT0),
                .SHIFT1(SHIFT1), .SHIFT2(SHIFT2)) dut (.sck(sck), .cs_n(cs_n), .mosi(mosi), .miso(miso), .read_addr(ra), .write_addr(wa), .read_data(rd), .write_data(wd), .memory_write(we));

`endif
    task transfer;
        input [7:0] outgoing;
        output [7:0] incoming;
        integer bit_number;
        begin
            for (bit_number=7; bit_number>=0; bit_number=bit_number-1) begin
                mosi = outgoing[bit_number];
                #500;
                incoming[bit_number] = miso;
                sck = 1;
                #500;
                sck = 0;
            end
        end
    endtask

    initial begin
        $readmemh("config.hex", config_image);
        $readmemh("inputs.hex", observations);
        $readmemh("expected.hex", answers);
        #100;
        cs_n = 1;
        #100;
        // A request before provisioning must have an error marker.
        cs_n = 0;
        transfer(8'h49, received);
        transfer(0, received);
        if (received !== 8'hE0) $fatal(1, "Expected unconfigured marker");
        cs_n = 1;
        #100;
        cs_n = 0;
        transfer(8'h50, received);
        for (i=0; i<COEFF_BYTES; i=i+1)
            transfer(config_image[i], received);
        transfer(0, received);
        if (received !== 8'hA5) $fatal(1, "Missing configuration acknowledgment");
        cs_n = 1;
        #100;
        for (v=0; v<VECTORS; v=v+1) begin
            cs_n = 0;
            transfer(8'h49, received);
            for (i=0; i<INPUTS_N; i=i+1)
                transfer(observations[v*INPUTS_N+i], received);
            for (i=0; i<WAIT_BYTES; i=i+1)
                transfer(0, received);
            transfer(0, received);
            if (received !== 8'hA5) $fatal(1, "No response for vector %d: %h", v, received);
            for (i=0; i<5; i=i+1) begin
                transfer(0, received);
                if (received !== answers[v*5+i])
                    $fatal(1, "Vector %d action %d got %h expected %h", v,i,received,answers[v*5+i]);
            end
            cs_n = 1;
            #100;
        end
        $display("PASS %0d vectors. Wire clocks per inference %0d.", VECTORS, 8*(INPUTS_N+7+WAIT_BYTES));
        $finish;
    end
endmodule
